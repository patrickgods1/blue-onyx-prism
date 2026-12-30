#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Removes the Blue Onyx Prism Windows service, its event log source and firewall rules, and
    restores the ServicesPipeTimeout that install_service.ps1 recorded before raising it.
.DESCRIPTION
    Keeps the data, like every uninstall of this program: the data root, the folder of the config
    the service starts with (--config; %ProgramData%\BlueOnyxPrism by default), holds the config,
    models, downloads, logs, the accounts and HTTPS key, and by default the dataset, reviewed
    labels and training runs. The script prints the command that deletes it
    (blue-onyx-prism-service.exe --remove-data-folder, which deletes a link inside it as the link
    and never what it leads to) and the install folder, which holds only the program. A dir the
    config names outside the data root stays too. An install by an earlier version of
    install_service.ps1 (no --config) kept its data in the install folder, which stays as well
    (docs/guides/install.md "Upgrading an archive install" says what to copy from it).
#>
param([int]$Port = 32168, [int]$HttpsPort = 32169)
# First: modules only from this shell's own folder and Windows PowerShell's (as
# install_service.ps1; a folder another account can write in PSModulePath could plant one).
$bopWinPsModules = [Environment]::GetFolderPath('System') + '\WindowsPowerShell\v1.0\Modules'
if ("$PSHOME\Modules" -ieq $bopWinPsModules) { $env:PSModulePath = $bopWinPsModules } else { $env:PSModulePath = "$PSHOME\Modules;$bopWinPsModules" }

Set-StrictMode -Version Latest
# Best effort: a failing step warns and the rest of the cleanup still runs.
$ErrorActionPreference = "Continue"
$ServiceName = "BlueOnyxPrismService"
$EventSource = "BlueOnyxPrism"

# The data root, from the service's command line before the service is deleted.
$InstallDir = Split-Path -Parent $PSScriptRoot
$DataRoot = $null
$registered = Get-CimInstance Win32_Service -Filter "Name='$ServiceName'" -OperationTimeoutSec 30 -ErrorAction SilentlyContinue
if ($registered -and [string]$registered.PathName -match '--config\s+"([^"]+)"') {
    $DataRoot = Split-Path -Parent $Matches[1]
}

$svc = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($svc) {
    if ($svc.Status -ne "Stopped") {
        Write-Host "Stopping $ServiceName ..."
        Stop-Service $ServiceName -Force
        Start-Sleep -Seconds 2
    }
    Write-Host "Deleting $ServiceName ..."
    $out = & sc.exe delete $ServiceName
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "sc.exe delete failed (exit $LASTEXITCODE): $out"
    } else {
        for ($i = 0; $i -lt 60 -and (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue); $i++) {
            Start-Sleep -Milliseconds 500
        }
        if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
            Write-Warning "$ServiceName is marked for deletion but still registered: another program (services.msc, Event Viewer) holds it open. It disappears when that program is closed or after a reboot."
        }
    }
} else {
    Write-Host "Service $ServiceName not installed."
}

foreach ($ruleName in @("Blue Onyx Prism ($Port)", "Blue Onyx Prism HTTPS ($HttpsPort)")) {
    if (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue) {
        Remove-NetFirewallRule -DisplayName $ruleName
        Write-Host "Removed firewall rule '$ruleName'."
    }
}

# ServicesPipeTimeout: put back the value recorded at install (-1 = it was not set), unless it was
# changed since (then someone else relies on the new value).
$ControlKey = "HKLM:\SYSTEM\CurrentControlSet\Control"
$StateKey = "HKLM:\SOFTWARE\BlueOnyxPrism"
$PipeTimeoutMs = 600000
$recorded = (Get-ItemProperty -Path $StateKey -Name PreviousServicesPipeTimeout -ErrorAction SilentlyContinue).PreviousServicesPipeTimeout
if ($null -ne $recorded) {
    $current = (Get-ItemProperty -Path $ControlKey -Name ServicesPipeTimeout -ErrorAction SilentlyContinue).ServicesPipeTimeout
    if ($null -ne $current -and [int64]$current -eq $PipeTimeoutMs -and [int64]$recorded -ne $PipeTimeoutMs) {
        if ([int64]$recorded -lt 0) {
            Remove-ItemProperty -Path $ControlKey -Name ServicesPipeTimeout
            Write-Host "Removed ServicesPipeTimeout (it was not set before the install; applies after a reboot)."
        } else {
            Set-ItemProperty -Path $ControlKey -Name ServicesPipeTimeout -Value ([int]$recorded) -Type DWord
            Write-Host "Restored ServicesPipeTimeout to $recorded ms (applies after a reboot)."
        }
    } elseif ($null -ne $current -and [int64]$current -ne $PipeTimeoutMs) {
        Write-Host "ServicesPipeTimeout was changed to $current ms after the install; left as is."
    }
    Remove-ItemProperty -Path $StateKey -Name PreviousServicesPipeTimeout
} else {
    Write-Host "No recorded ServicesPipeTimeout (installed by an older script); left as is. Remove HKLM\SYSTEM\CurrentControlSet\Control\ServicesPipeTimeout by hand if nothing else needs it."
}
# The key goes once nothing is left in it (the MSI keeps values of its own there).
if (Test-Path -LiteralPath $StateKey) {
    $k = Get-Item -LiteralPath $StateKey
    if ($k.ValueCount -eq 0 -and $k.SubKeyCount -eq 0) { Remove-Item -LiteralPath $StateKey -Force }
}

try {
    if ([System.Diagnostics.EventLog]::SourceExists($EventSource)) {
        Remove-EventLog -Source $EventSource
        Write-Host "Removed event log source $EventSource."
    }
} catch { Write-Warning "Could not remove event log source: $_" }

$exe = Join-Path $InstallDir "blue-onyx-prism-service.exe"
# The commands below are to be pasted into PowerShell: a ' inside a single-quoted path is doubled.
function Get-Quoted([string]$Text) { return "'" + $Text.Replace("'", "''") + "'" }
if ($DataRoot) {
    Write-Host "Done. Kept the data root ${DataRoot}: the config, models, downloads, logs, accounts and HTTPS key,"
    Write-Host "dataset, reviewed labels and training runs. To delete it (as administrator):"
    Write-Host "  & $(Get-Quoted $exe) --remove-data-folder $(Get-Quoted $DataRoot)"
    Write-Host "Kept the program in $InstallDir. To delete it, from another folder: Remove-Item -LiteralPath $(Get-Quoted $InstallDir) -Recurse -Force"
} else {
    # The folder of an earlier version's install: its service's account could change everything in
    # it, so it may hold links; only the link-safe delete (never into a link) of a newer release's
    # blue-onyx-prism-service.exe is named, never a delete by path.
    Write-Host "Done. Kept ${InstallDir}: the program and, from an install by an earlier version of install_service.ps1,"
    Write-Host "its config, models, downloads, dataset, reviewed labels and training runs. Copy what you keep as docs/guides/install.md"
    Write-Host """Upgrading an archive install"" says; to delete it afterwards (as administrator), with the new release's program:"
    Write-Host "  & '<new install dir>\blue-onyx-prism-service.exe' --remove-data-folder $(Get-Quoted $InstallDir)"
}
