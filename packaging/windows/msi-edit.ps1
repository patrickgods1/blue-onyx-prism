<#
.SYNOPSIS
    Helper of smoke-test.ps1 (dot-sourced): a copy of an MSI changed through the Windows Installer
    database API, to install an older build of this MSI that CI has no package of.
.DESCRIPTION
    New-BopLocalServiceBuild writes a copy of this MSI whose service runs as
    NT AUTHORITY\LocalService, as every MSI before S1d did, with a new ProductCode and PackageCode
    and the ProductVersion 0.0.1, so this MSI upgrades it (MajorUpgrade: same UpgradeCode, an older
    version). Round 8 installs the copy, then this MSI over it: the service account changes from
    LocalService to its virtual account NT SERVICE\BlueOnyxPrismService in that upgrade. Nothing is
    installed here: only the copy's tables change (msiexec runs in smoke-test.ps1).
    test-msi-edit.ps1 runs it against a database it makes (tests/it/msi_edit_script.rs).
#>

# A method of a Windows Installer COM object (-Get / -Set: a property, which may take
# arguments, such as SummaryInformation.Property(9)). By InvokeMember: PowerShell 7 sees no
# methods on these objects (they have no type information it reads), Windows PowerShell does.
function Invoke-BopCom($Object, [string]$Name, [object[]]$Arguments = @(), [switch]$Get, [switch]$Set) {
    $how = if ($Get) { [System.Reflection.BindingFlags]::GetProperty } elseif ($Set) { [System.Reflection.BindingFlags]::SetProperty } else { [System.Reflection.BindingFlags]::InvokeMethod }
    # Plain values: a PowerShell-wrapped string is a type mismatch to the COM object.
    $plain = [object[]]@($Arguments | ForEach-Object { if ($_ -is [psobject]) { $_.PSObject.BaseObject } else { $_ } })
    return $Object.GetType().InvokeMember($Name, $how, $null, $Object, $plain)
}

# One SQL statement against the database $Db (an open WindowsInstaller.Database).
function Invoke-BopMsiSql($Db, [string]$Sql) {
    $view = (Invoke-BopCom $Db 'OpenView' @($Sql))
    try {
        [void](Invoke-BopCom $view 'Execute')
    } finally {
        [void](Invoke-BopCom $view 'Close')
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($view)
    }
}

# Every row of one column of a SELECT, as strings.
function Get-BopMsiColumn($Db, [string]$Sql) {
    $view = (Invoke-BopCom $Db 'OpenView' @($Sql))
    $out = @()
    try {
        [void](Invoke-BopCom $view 'Execute')
        while ($true) {
            $rec = (Invoke-BopCom $view 'Fetch')
            if ($null -eq $rec) { break }
            $out += (Invoke-BopCom $rec 'StringData' @(1) -Get)
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($rec)
        }
    } finally {
        [void](Invoke-BopCom $view 'Close')
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($view)
    }
    return $out
}

# Copies $From to $To and changes the copy: the service's account LocalService, a new ProductCode,
# ProductVersion $Version, a new PackageCode (summary information property 9). Returns what the
# copy now says: @{ StartName; ProductCode; ProductVersion; PackageCode }.
function New-BopLocalServiceBuild([string]$From, [string]$To, [string]$Version = '0.0.1') {
    Copy-Item -LiteralPath $From -Destination $To -Force
    $productCode = '{' + [guid]::NewGuid().ToString().ToUpperInvariant() + '}'
    $packageCode = '{' + [guid]::NewGuid().ToString().ToUpperInvariant() + '}'
    $installer = New-Object -ComObject WindowsInstaller.Installer
    try {
        # msiOpenDatabaseModeTransact (1): changes are written by Commit.
        $db = (Invoke-BopCom $installer 'OpenDatabase' @($To, 1))
        try {
            $services = @(Get-BopMsiColumn $db 'SELECT `ServiceInstall` FROM `ServiceInstall`')
            if ($services.Count -ne 1) { throw "$To has $($services.Count) ServiceInstall rows, expected 1" }
            Invoke-BopMsiSql $db "UPDATE ``ServiceInstall`` SET ``StartName``='NT AUTHORITY\LocalService'"
            Invoke-BopMsiSql $db "UPDATE ``Property`` SET ``Value``='$productCode' WHERE ``Property``='ProductCode'"
            Invoke-BopMsiSql $db "UPDATE ``Property`` SET ``Value``='$Version' WHERE ``Property``='ProductVersion'"
            # The summary information through the open database (20 updates at most), persisted
            # before the commit. Property(9) is a parameterized property: set by InvokeMember.
            $si = (Invoke-BopCom $db 'SummaryInformation' @(20) -Get)
            try {
                [void](Invoke-BopCom $si 'Property' @(9, $packageCode) -Set)
                [void](Invoke-BopCom $si 'Persist')
            } finally {
                [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($si)
            }
            [void](Invoke-BopCom $db 'Commit')
        } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
        }
        # Read back from the file.
        $db = (Invoke-BopCom $installer 'OpenDatabase' @($To, 0))
        try {
            $si = (Invoke-BopCom $db 'SummaryInformation' @(0) -Get)
            try {
                $package = Invoke-BopCom $si 'Property' @(9) -Get
            } finally {
                [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($si)
            }
            return @{
                StartName = @(Get-BopMsiColumn $db 'SELECT `StartName` FROM `ServiceInstall`')[0]
                ProductCode = @(Get-BopMsiColumn $db "SELECT ``Value`` FROM ``Property`` WHERE ``Property``='ProductCode'")[0]
                ProductVersion = @(Get-BopMsiColumn $db "SELECT ``Value`` FROM ``Property`` WHERE ``Property``='ProductVersion'")[0]
                PackageCode = "$package"
                WantProductCode = $productCode
                WantPackageCode = $packageCode
            }
        } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
        }
    } finally {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
    }
}
