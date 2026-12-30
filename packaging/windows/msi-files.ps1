<#
.SYNOPSIS
    Prints the tables of an MSI that say which files it installs where, for scripts/ci/check_move.py.
.DESCRIPTION
    One line for each row: the table's name (File, Component, Directory), then its columns, separated by
    tabs. check_move.py joins them (msi_rows). Reads only; nothing is installed.
#>
param([Parameter(Mandatory)][string]$Path)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'msi-edit.ps1')

$installer = New-Object -ComObject WindowsInstaller.Installer
# msiOpenDatabaseModeReadOnly (0).
$db = (Invoke-BopCom $installer 'OpenDatabase' @((Resolve-Path -LiteralPath $Path).Path, 0))
try {
    foreach ($table in @('File', 'File', 'Component_', 'FileName'), @('Component', 'Component', 'Directory_'), @('Directory', 'Directory', 'Directory_Parent', 'DefaultDir')) {
        $columns = @($table | Select-Object -Skip 1)
        $view = (Invoke-BopCom $db 'OpenView' @("SELECT ``$($columns -join '`, `')`` FROM ``$($table[0])``"))
        [void](Invoke-BopCom $view 'Execute')
        while ($null -ne ($rec = (Invoke-BopCom $view 'Fetch'))) {
            $values = foreach ($i in 1..$columns.Count) { Invoke-BopCom $rec 'StringData' @($i) -Get }
            Write-Output ((@($table[0]) + @($values)) -join "`t")
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($rec)
        }
        [void](Invoke-BopCom $view 'Close')
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($view)
    }
} finally {
    [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
    [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
}
