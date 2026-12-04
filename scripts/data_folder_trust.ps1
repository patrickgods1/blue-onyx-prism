<#
.SYNOPSIS
    Trust checks of Blue Onyx Prism's data and install folders, shared by the MSI and
    scripts/install_service.ps1.
.DESCRIPTION
    An account that owns a folder may always change its permissions (implicit WRITE_DAC), and a
    link (junction or symlink) in place of a folder sends what is written there elsewhere. So a
    folder another account created before the install, or a link in its place, is never adopted:
    it is moved aside as a whole, renamed beside it to
    <name>.untrusted-<yyyyMMddHHmmss>-<8 random hex digits> (nothing is deleted; renaming a link
    renames the link itself, never what it points to). Nothing here walks a tree: only the folder
    named and the entries directly in it are looked at, and only renamed.

    The MSI runs this file twice as SYSTEM, from the program folder (admin-only):
      -Phase Before  before the data folder's protected DACL is set (ProtectDataFolder):
                     a data folder that is a link, or whose owner cannot be read or is not
                     Administrators or SYSTEM, is moved aside and made again. Then, when its DACL
                     is not protected (a new folder, or one from 0.1.0 / 0.2.0, where every local
                     account could write in every folder below it), its rebuildable folders
                     (openvino, onnxruntime, tools, cache, auth) are moved aside whatever their
                     owner: a file planted in one could keep its place there. So are their
                     siblings named .<folder>.* (.openvino.pending, an update the service swaps
                     in at its next start; .openvino.old-<pid> or .openvino.staging, which it
                     puts back when openvino is missing). They are downloaded or made again. A
                     folder already protected (an install of this version) keeps them.
      -Phase After   after ProtectDataFolder, when other accounts can no longer add entries: every
                     entry directly in the data folder, file or folder, that is a link or is owned
                     by anything but Administrators, SYSTEM or Local Service (the service) is
                     moved aside. That closes the window between the two phases: whatever was
                     planted in it belongs to its planter.
    install_service.ps1 dot-sources this file for the same functions (archive installs).

    Owners are read from the SDDL text (Get-Acl's Sddl starts O:<owner>), and the aliases there
    (BA, SY, LS, NS, ...) are mapped to SIDs: language-neutral, and no .NET type or method, so it
    runs in Constrained Language mode too. Any error reading a folder counts against it. Output goes
    to the console, which the MSI's WixQuietExec copies into the install log; a folder that cannot
    be moved aside after a few tries is an error (exit 1), which stops the install.
.PARAMETER Root
    The data folder.
.PARAMETER Phase
    Before or After (the MSI). Empty when dot-sourced: only the functions are defined.
#>
param(
    [string]$Root = "",
    [string]$Phase = ""
)

# SDDL aliases of well-known accounts and groups, as SIDs.
$BopAliasSid = @{
    "BA" = "S-1-5-32-544"; "SY" = "S-1-5-18"; "LS" = "S-1-5-19"; "NS" = "S-1-5-20"
    "BU" = "S-1-5-32-545"; "AU" = "S-1-5-11"; "WD" = "S-1-1-0"; "IU" = "S-1-5-4"; "CO" = "S-1-3-0"
    "BG" = "S-1-5-32-546"; "PU" = "S-1-5-32-547"
}
# Administrators and SYSTEM.
$BopAdminSids = @("S-1-5-32-544", "S-1-5-18")
# Groups every local account (or every interactive one) is in: Everyone, Users, Authenticated
# Users, INTERACTIVE.
$BopBroadSids = @("S-1-1-0", "S-1-5-32-545", "S-1-5-11", "S-1-5-4")
# Folders of the data root that are downloaded or made again when missing (with their staged
# siblings .<name>.pending / .staging / .old-<pid>, see Test-BopRebuildableName).
$BopRebuildable = @("openvino", "onnxruntime", "tools", "cache", "auth")
# Access bits that let an account change a folder or what is in it (FILE_WRITE_DATA,
# FILE_APPEND_DATA, FILE_DELETE_CHILD, DELETE, WRITE_DAC, WRITE_OWNER, GENERIC_WRITE, GENERIC_ALL),
# and the SDDL letter codes of the same rights.
$BopWriteMask = 0x2 -bor 0x4 -bor 0x40 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x40000000 -bor 0x10000000
$BopWriteCodes = @("FA", "FW", "GA", "GW", "DC", "LC", "DT", "SD", "WD", "WO")

# $Text (an SDDL alias or a SID) as a SID.
function ConvertTo-BopSid([string]$Text) {
    $sid = $BopAliasSid[$Text]
    if ($sid) { return $sid }
    return $Text
}

# The SDDL of $Path, $null when it cannot be read.
function Get-BopSddl([string]$Path) {
    try { return (Get-Acl -LiteralPath $Path -ErrorAction Stop).Sddl } catch { return $null }
}

# The owner SID of $Path, $null when it cannot be read.
function Get-BopOwnerSid([string]$Path) {
    $sddl = Get-BopSddl $Path
    if ($sddl -and $sddl -match '^O:([^:]+?)[GDS]:') { return (ConvertTo-BopSid $Matches[1]) }
    return $null
}

# Whether an entry exists at $Path (a link whose target is gone included).
function Test-BopExists([string]$Path) {
    return ($null -ne (Get-Item -LiteralPath $Path -Force -ErrorAction SilentlyContinue))
}

# Whether $Path is a link (junction, symlink, any reparse point); true when it cannot be read.
function Test-BopLink([string]$Path) {
    try { $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop } catch { return $true }
    return ($item.Attributes -like "*ReparsePoint*")
}

# Whether $Path is no link and owned by one of $Sids.
function Test-BopTrusted([string]$Path, [string[]]$Sids) {
    if (Test-BopLink $Path) { return $false }
    $owner = Get-BopOwnerSid $Path
    return ($null -ne $owner -and $Sids -contains $owner)
}

# Whether the DACL of $Path is protected (inherits nothing): SDDL D:P...
function Test-BopProtected([string]$Path) {
    $sddl = Get-BopSddl $Path
    return ($null -ne $sddl -and $sddl -match 'D:[PARI]*P')
}

# Whether an allow entry of $Path's DACL (inherit-only ones included: they reach what is created
# inside) lets Everyone, Users, Authenticated Users or INTERACTIVE write. True when unreadable.
function Test-BopBroadWrite([string]$Path) {
    $sddl = Get-BopSddl $Path
    if ($null -eq $sddl) { return $true }
    $parts = @($sddl -split 'D:', 2)
    if ($parts.Count -lt 2 -or -not $parts[1]) { return $false }
    $dacl = $parts[1]
    # Up to the SACL, if any; then one "(type;flags;rights;object;inherited object;trustee)" each.
    $dacl = ($dacl -split '\)S:', 2)[0]
    foreach ($ace in ($dacl -split '\(' | Select-Object -Skip 1)) {
        $f = ($ace.TrimEnd(')')) -split ';'
        if ($f.Count -lt 6 -or $f[0] -ne "A") { continue }
        if ($BopBroadSids -notcontains (ConvertTo-BopSid $f[5])) { continue }
        $rights = $f[2]
        if ($rights -like "0x*") {
            if (([long]$rights) -band $BopWriteMask) { return $true }
        } else {
            for ($i = 0; $i + 1 -lt $rights.Length; $i += 2) {
                if ($BopWriteCodes -contains $rights.Substring($i, 2)) { return $true }
            }
        }
    }
    return $false
}

# Rename $Path to <name>.untrusted-<time>-<random> beside it, a few tries apart (an antivirus or
# the indexer may hold it for a moment); $Recreate: make an empty folder in its place. The new
# name, or an error after the last try.
function Move-BopAside([string]$Path, [bool]$Recreate) {
    $leaf = Split-Path -Leaf $Path
    $last = $null
    $moved = $null
    for ($try = 1; $try -le 5 -and -not $moved; $try++) {
        $name = "$leaf.untrusted-" + (Get-Date -Format yyyyMMddHHmmss) + "-" + ("{0:x8}" -f (Get-Random -Minimum 0 -Maximum 2147483647))
        try {
            Rename-Item -LiteralPath $Path -NewName $name -ErrorAction Stop
            $moved = $name
        } catch {
            $last = $_
            Start-Sleep -Milliseconds (300 * $try)
        }
    }
    if (-not $moved) {
        throw "could not move $Path aside after 5 tries ($last); close what holds files in it (Explorer, an antivirus scan) and run the installer again"
    }
    Write-Host "blue-onyx-prism: moved $Path aside to $moved (a link, or owned by another account; nothing deleted: look through it, then delete it)"
    if ($Recreate) { New-Item -ItemType Directory -Path $Path -ErrorAction Stop | Out-Null }
    return $moved
}

# Whether an entry of the data root named $Name is a rebuildable folder or one of its staged
# siblings (.openvino.pending, .openvino.old-123, ...).
function Test-BopRebuildableName([string]$Name) {
    foreach ($r in $BopRebuildable) {
        if ($Name -eq $r -or $Name -like ".$r.*") { return $true }
    }
    return $false
}

# Phase Before (see the description): $Root trusted (owned by one of $Sids, default Administrators
# and SYSTEM) or made again, then its rebuildable folders and their staged siblings moved aside
# when its DACL is not protected.
function Invoke-BopBefore([string]$Root, [string[]]$Sids = $BopAdminSids) {
    if (-not (Test-BopExists $Root)) {
        New-Item -ItemType Directory -Path $Root -ErrorAction Stop | Out-Null
    } elseif (-not (Test-BopTrusted $Root $Sids)) {
        Move-BopAside $Root $true | Out-Null
    }
    if (-not (Test-BopProtected $Root)) {
        foreach ($item in @(Get-ChildItem -LiteralPath $Root -Force -ErrorAction Stop)) {
            if ($item.Name -like "*.untrusted-*") { continue }
            if (Test-BopRebuildableName $item.Name) { Move-BopAside $item.FullName $false | Out-Null }
        }
    }
}

# Phase After (see the description): every entry directly in $Root that is a link or not owned by
# one of $Sids is moved aside (entries an earlier pass moved aside are left as they are).
function Invoke-BopAfter([string]$Root, [string[]]$Sids) {
    foreach ($item in @(Get-ChildItem -LiteralPath $Root -Force -ErrorAction Stop)) {
        if ($item.Name -like "*.untrusted-*") { continue }
        if (-not (Test-BopTrusted $item.FullName $Sids)) { Move-BopAside $item.FullName $false | Out-Null }
    }
}

if ($Phase) {
    $ErrorActionPreference = "Stop"
    try {
        if (-not $Root) { throw "-Root is required" }
        switch ($Phase) {
            "Before" { Invoke-BopBefore $Root }
            "After" { Invoke-BopAfter $Root ($BopAdminSids + @("S-1-5-19")) }
            default { throw "unknown -Phase '$Phase' (Before or After)" }
        }
        exit 0
    } catch {
        Write-Host "blue-onyx-prism: error: $_"
        exit 1
    }
}
