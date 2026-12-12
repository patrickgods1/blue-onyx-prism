<#
.SYNOPSIS
    Test of msi-edit.ps1 (tests/it/msi_edit_script.rs; no administrator rights, nothing installed):
    New-BopLocalServiceBuild against a database made here with the tables it changes (Property,
    ServiceInstall) and a summary information stream, the way WiX writes them. Prints "all ok" at
    the end; any failure throws.
#>
param([Parameter(Mandatory)][string]$Dir)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'msi-edit.ps1')

function Check([bool]$Ok, [string]$What) {
    if (-not $Ok) { throw "FAILED: $What" }
    Write-Host "ok: $What"
}

$from = Join-Path $Dir 'this.msi'
$to = Join-Path $Dir 'localservice.msi'
$oldProduct = '{11111111-2222-3333-4444-555555555555}'
$oldPackage = '{66666666-7777-8888-9999-AAAAAAAAAAAA}'
$installer = New-Object -ComObject WindowsInstaller.Installer
try {
    # msiOpenDatabaseModeCreate (3).
    $db = (Invoke-BopCom $installer 'OpenDatabase' @($from, 3))
    try {
        Invoke-BopMsiSql $db 'CREATE TABLE `Property` (`Property` CHAR(72) NOT NULL, `Value` LONGCHAR NOT NULL LOCALIZABLE PRIMARY KEY `Property`)'
        Invoke-BopMsiSql $db 'CREATE TABLE `ServiceInstall` (`ServiceInstall` CHAR(72) NOT NULL, `Name` CHAR(255) NOT NULL, `StartName` CHAR(255) PRIMARY KEY `ServiceInstall`)'
        Invoke-BopMsiSql $db "INSERT INTO ``Property`` (``Property``, ``Value``) VALUES ('ProductCode', '$oldProduct')"
        Invoke-BopMsiSql $db "INSERT INTO ``Property`` (``Property``, ``Value``) VALUES ('ProductVersion', '0.3.0')"
        Invoke-BopMsiSql $db "INSERT INTO ``Property`` (``Property``, ``Value``) VALUES ('UpgradeCode', '{6B1D7C52-3E0A-4F5B-9C6E-8A2F41D0B7E3}')"
        Invoke-BopMsiSql $db "INSERT INTO ``ServiceInstall`` (``ServiceInstall``, ``Name``, ``StartName``) VALUES ('BlueOnyxPrismServiceInstall', 'BlueOnyxPrismService', 'NT SERVICE\BlueOnyxPrismService')"
        $si = (Invoke-BopCom $db 'SummaryInformation' @(20) -Get)
        [void](Invoke-BopCom $si 'Property' @(9, $oldPackage) -Set)
        [void](Invoke-BopCom $si 'Persist')
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($si)
        [void](Invoke-BopCom $db 'Commit')
    } finally {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
    }
} finally {
    [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
}
$before = (Get-FileHash -LiteralPath $from -Algorithm SHA256).Hash

$got = New-BopLocalServiceBuild $from $to
Check ($got.StartName -ceq 'NT AUTHORITY\LocalService') "the copy's service runs as LocalService ($($got.StartName))"
Check ($got.ProductVersion -ceq '0.0.1') "the copy is version 0.0.1 ($($got.ProductVersion))"
Check ($got.ProductCode -ceq $got.WantProductCode -and $got.ProductCode -ne $oldProduct) "the copy has a new ProductCode ($($got.ProductCode))"
Check ($got.PackageCode -ceq $got.WantPackageCode -and $got.PackageCode -ne $oldPackage) "the copy has a new PackageCode ($($got.PackageCode))"
Check ((Get-FileHash -LiteralPath $from -Algorithm SHA256).Hash -eq $before) 'the MSI it was copied from is unchanged'

$again = New-BopLocalServiceBuild $from (Join-Path $Dir 'again.msi')
Check ($again.ProductCode -ne $got.ProductCode -and $again.PackageCode -ne $got.PackageCode) 'each copy gets codes of its own'

# Two ServiceInstall rows: refused, the copy left unchanged in what matters.
$two = Join-Path $Dir 'two.msi'
Copy-Item -LiteralPath $from -Destination $two
$installer = New-Object -ComObject WindowsInstaller.Installer
try {
    $db = (Invoke-BopCom $installer 'OpenDatabase' @($two, 1))
    try {
        Invoke-BopMsiSql $db "INSERT INTO ``ServiceInstall`` (``ServiceInstall``, ``Name``, ``StartName``) VALUES ('Other', 'Other', 'LocalSystem')"
        [void](Invoke-BopCom $db 'Commit')
    } finally {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
    }
} finally {
    [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
}
$threw = $false
try { [void](New-BopLocalServiceBuild $two (Join-Path $Dir 'two-out.msi')) } catch { $threw = $_.Exception.Message -match '2 ServiceInstall rows' }
Check $threw 'an MSI with two services is refused'
Write-Host 'all ok'
