<#
.SYNOPSIS
    DIAGNOSTIC, temporary (S1b, PR #261): edits an MSI's tables to take back one difference from
    main's MSI at a time, for the repair diagnostic in packaging.yml (no build needed).
.PARAMETER Msi
    The MSI to edit in place.
.PARAMETER Edits
    Comma-separated: seq (RemoveExistingProducts back at 1401), norefuse (no RefuseInstallFolder),
    datadir (main's Permanent DataDirComponent with CreateFolder back), nosys (System64Folder out
    of the Directory table, RemoveProgramFolder's directory back to CommonAppDataFolder), noscript
    (no data_folder.ps1 component and no BopDataFolder actions), nolog (no MsiLogging), pauses
    (12 s waits between the repair's steps), pausestop, pausestart, waitstop (StopServices waits), startwait,
    nostart (no StartServices).
#>
param([Parameter(Mandatory)][string]$Msi, [string]$Edits = '')
$ErrorActionPreference = 'Stop'
$sql = @{
    seq      = @("UPDATE ``InstallExecuteSequence`` SET ``Sequence``=1401 WHERE ``Action``='RemoveExistingProducts'")
    norefuse = @("DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='RefuseInstallFolder'")
    datadir  = @(
        "INSERT INTO ``Component`` (``Component``, ``ComponentId``, ``Directory_``, ``Attributes``) VALUES ('DataDirComponent', '{2D8F6A14-5B7C-4E39-A0D1-93C4E7B15F68}', 'DATADIR', 272)",
        "INSERT INTO ``CreateFolder`` (``Directory_``, ``Component_``) VALUES ('DATADIR', 'DataDirComponent')",
        "INSERT INTO ``FeatureComponents`` (``Feature_``, ``Component_``) VALUES ('Main', 'DataDirComponent')")
    nosys    = @(
        "UPDATE ``CustomAction`` SET ``Source``='CommonAppDataFolder' WHERE ``Action``='RemoveProgramFolder'",
        "DELETE FROM ``Directory`` WHERE ``Directory``='System64Folder'")
    noscript = @(
        "DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='BopDataFolder'",
        "DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='SetBopDataFolder'",
        "DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='BopDataFolderRemove'",
        "DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='SetBopDataFolderRemove'",
        "DELETE FROM ``FeatureComponents`` WHERE ``Component_``='DataFolderScriptComponent'",
        "DELETE FROM ``MsiFileHash`` WHERE ``File_``='DataFolderScript'",
        "DELETE FROM ``File`` WHERE ``File``='DataFolderScript'",
        "DELETE FROM ``Component`` WHERE ``Component``='DataFolderScriptComponent'")
    nolog    = @("DELETE FROM ``Property`` WHERE ``Property``='MsiLogging'")
    pauses   = @()
    pausestop  = @()
    pausestart = @()
    # The candidate fix: StopServices waits for the service to stop before files are replaced.
    # nostart: StartServices out of the sequence (the diagnostic starts the service itself).
    nostart  = @("DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='StartServices'")
    waitstop = @("UPDATE ``ServiceControl`` SET ``Wait``=1 WHERE ``ServiceControl``='BlueOnyxPrismServiceControl'")
    # startwait: the start row of the two-row MSI waits too (as the one-row waitstop variant did).
    startwait = @("UPDATE ``ServiceControl`` SET ``Wait``=1 WHERE ``ServiceControl``='BlueOnyxPrismServiceStart'")
}
# pauses: deferred 12 s waits (as SYSTEM, ping; repair only) between the actions of the repair, so
# the live status reporter can see which step the runner is lost after. pausestop: only the one
# right after StopServices; pausestart: only the one right before StartServices.
$pauseAt = @{ PauseAfterStop = 1950; PauseAfterFiles = 4004; PauseAfterInstallServices = 5850; PauseBeforeStart = 5899; PauseAfterStart = 5950 }
$pauseSets = @{ pauses = @($pauseAt.Keys); pausestop = @('PauseAfterStop'); pausestart = @('PauseBeforeStart') }
foreach ($set in $pauseSets.Keys) {
    foreach ($name in $pauseSets[$set]) {
        $sql[$set] += "INSERT INTO ``CustomAction`` (``Action``, ``Type``, ``Source``, ``Target``) VALUES ('$name', 3106, 'CommonAppDataFolder', '`"C:\Windows\System32\cmd.exe`" /c ping -n 13 127.0.0.1')"
        $sql[$set] += "INSERT INTO ``InstallExecuteSequence`` (``Action``, ``Condition``, ``Sequence``) VALUES ('$name', 'Installed', $($pauseAt[$name]))"
    }
}
$list = @($Edits -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$installer = New-Object -ComObject WindowsInstaller.Installer
$db = $installer.OpenDatabase($Msi, $(if ($list.Count -gt 0) { 1 } else { 0 }))
foreach ($e in $list) {
    if (-not $sql.ContainsKey($e)) { throw "unknown edit '$e'" }
    foreach ($q in $sql[$e]) {
        "SQL ($e): $q"
        $v = $db.OpenView($q); $v.Execute(); $v.Close()
    }
}
if ($list.Count -gt 0) { $db.Commit() }
foreach ($q in "SELECT ``ServiceControl``, ``Event`` FROM ``ServiceControl``", "SELECT ``ServiceControl``, ``Wait`` FROM ``ServiceControl``", "SELECT ``Action``, ``Sequence`` FROM ``InstallExecuteSequence``", "SELECT ``Component``, ``Directory_`` FROM ``Component``", "SELECT ``Directory``, ``Directory_Parent`` FROM ``Directory``") {
    $v = $db.OpenView($q); $v.Execute()
    $rows = while ($r = $v.Fetch()) { "$($r.StringData(1))=$($r.StringData(2))" }
    $v.Close()
    "$($q.Split(' ')[-1]): $($rows -join ', ')"
}
[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
[GC]::Collect(); [GC]::WaitForPendingFinalizers()
