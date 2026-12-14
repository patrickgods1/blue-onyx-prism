<#
.SYNOPSIS
    The Windows data-folder rule: fail closed. Shared by the MSI and scripts\install_service.ps1.
.DESCRIPTION
    A data folder holds the service's config, its HTTPS key and accounts (auth), and the OpenVINO /
    ONNX Runtime DLLs it loads. Whoever can write it controls the service, so it is used only when
    nobody but Administrators, SYSTEM and the service's own account could ever have written it.
    Nothing here repairs or moves aside a folder that fails the rule: setup stops, names why, and
    the README's "Upgrading from 0.2.0 or earlier" is the one manual way on.

    - A new folder is made in one call with its owner (Administrators) and protected DACL
      (New-BopProtectedFolder): it is never, not even for an instant, writable by other accounts,
      so nobody can turn it into a junction or put a file in it. It is checked again afterwards:
      a folder someone else made first (CreateDirectory does not fail on an existing one) fails.
    - An existing folder is accepted only when it is a real folder (not a junction, symbolic link
      or any other reparse point), owned by Administrators or SYSTEM, its DACL protected, and no
      allow entry gives a write, delete or permission right to anyone but Administrators, SYSTEM
      and the service's account (Get-BopFolderProblems). A NULL DACL, or no DACL (exFAT), fails.
      Such a folder can only hold what those accounts wrote, so its contents are not walked.
    - Above it, no folder up to the drive root may let anyone else rename or delete it
      (Get-BopAncestorProblems): a renamed parent would let them put another folder in its place.
    - Descriptors are read with DirectoryInfo.GetAccessControl, which opens a junction
      itself and never its target, so a folder swapped for a link between two reads shows the
      link's own owner (whoever made it) and fails.

    The MSI installs this file into its program folder (only C:\Program Files\Blue Onyx Prism: the
    folder cannot be chosen, and only administrators can make or change it) and runs it as SYSTEM
    from there, with -BopMode Install after InstallFiles and -BopMode Remove before RemoveFiles
    (WixQuietExec copies the output into the MSI log), passing the folders Windows Installer
    resolved: -BopRoot [DATADIR] (the folder of the config the service starts with) and
    -BopProgramFolder [ProgramFiles64Folder]Blue Onyx Prism. Both must equal the folders Windows
    knows, and the script must run from <program folder>\scripts (Get-BopMsiFolderProblem, always
    in -BopMode, so an empty $PSScriptRoot fails too): a DATADIR=, CommonAppDataFolder= or
    ProgramFiles64Folder= on the msiexec command line would otherwise have setup check one folder
    while the service uses another. As the MSI's step it first sets
    PSModulePath to Windows PowerShell's own modules (see the top of the code). Not as -EncodedCommand text inside the
    MSI: Microsoft Defender blocks a compressed encoded PowerShell command line as malware
    (!#SLF:CMD_HSTR:General.ML.B, seen while testing this). scripts\install_service.ps1 and the
    tests dot-source it with no arguments, which only defines the functions. Needs Windows
    PowerShell 5.1 or later in Full Language mode (Constrained Language can neither read a
    security descriptor this way nor make a folder with one in one call: setup stops and says so).

    Pure parts (Get-BopSddlProblems, Get-BopRightsProblems, Test-BopSddlExact) work on SDDL text
    and are tested by tests/it/data_folder_script.rs through packaging\windows\test-data-folder.ps1.
.PARAMETER BopMode
    Install or Remove: run that MSI step and exit with its code. Empty (dot-sourced): define the
    functions only. The MSI passes -BopRoot and -BopProgramFolder as above; the other parameters
    exist for the tests (folders of their own with -BopAnyFolders, the runner in Administrators'
    place), and the MSI passes none of them (tests/it/data_folder_script.rs checks main.wxs). Every
    name starts with Bop because a dot-sourced script's parameters land in the caller's scope.
#>
param(
    [ValidateSet('', 'Install', 'Remove')][string]$BopMode = '',
    [string]$BopRoot = '',
    [string]$BopProgramFolder = '',
    [string]$BopOwner = '',
    [string[]]$BopOwners = @(),
    [string]$BopAdmin = '',
    [switch]$BopAnyFolders
)
# First, before any cmdlet runs: as the MSI's step this runs as SYSTEM, and PowerShell loads a
# cmdlet's module (Microsoft.PowerShell.Utility for Write-Host, ...) from the first folder of
# PSModulePath that has one. A folder in the machine's PSModulePath that other accounts can write
# (some programs' installers add one) would let them plant a module of that name. Windows
# PowerShell's own modules only. A string, not Join-Path: that cmdlet would load
# Microsoft.PowerShell.Management from the old path. Dot-sourced (scripts\install_service.ps1,
# which may run in PowerShell 7, and the tests), the caller's path stays.
if ($BopMode) { $env:PSModulePath = "$PSHOME\Modules" }

# Well-known SIDs (never account names: they are translated on a non-English Windows).
$BopBA = 'S-1-5-32-544'                                   # BUILTIN\Administrators
$BopSY = 'S-1-5-18'                                       # NT AUTHORITY\SYSTEM
$BopLS = 'S-1-5-19'                                       # NT AUTHORITY\LOCAL SERVICE (the MSI's service account)
$BopCO = 'S-1-3-0'                                        # CREATOR OWNER (inherit-only entries)
$BopOW = 'S-1-3-4'                                        # OWNER RIGHTS
# NT SERVICE\BlueOnyxPrismService, the service's own SID (Get-BopServiceSid 'BlueOnyxPrismService';
# test-data-folder.ps1 checks it). The MSI sets the service's SID type to unrestricted, so its token
# holds this SID besides LocalService, and the data folder is granted to it, not to LocalService,
# an account every LocalService service shares.
$BopSvc = 'S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847'
$BopTI = 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464' # NT SERVICE\TrustedInstaller

# Rights that only read: list / read data 0x1, read EA 0x8, traverse / execute 0x20, read
# attributes 0x80, READ_CONTROL, SYNCHRONIZE, GENERIC_EXECUTE, GENERIC_READ. Every other bit
# (write, append / add folder, write EA, delete child, write attributes, DELETE, WRITE_DAC,
# WRITE_OWNER, GENERIC_WRITE, GENERIC_ALL, and bits that mean nothing yet) counts as a change.
$BopReadOnly = [int64]0x1 -bor 0x8 -bor 0x20 -bor 0x80 -bor 0x20000 -bor 0x100000 -bor 0x20000000 -bor 2147483648
# Rights on a folder that let an account delete or rename it, or give itself that right:
# DELETE, WRITE_DAC, WRITE_OWNER, MAXIMUM_ALLOWED, GENERIC_ALL.
$BopDeleteSelf = [int64]0x10000 -bor 0x40000 -bor 0x80000 -bor 0x2000000 -bor 0x10000000
# Rights on a folder that let an account delete or rename what is in it: FILE_DELETE_CHILD and
# the same escalations.
$BopDeleteChild = [int64]0x40 -bor 0x40000 -bor 0x80000 -bor 0x2000000 -bor 0x10000000

# The data folder's DACL (protected; every folder and file below inherits it): Administrators and
# SYSTEM full control, $Service modify on what is inside it but not on the folder itself
# (Get-BopModifyAces), OWNER RIGHTS read-permissions, and with -UsersReadFiles, Users read and
# execute on the folder itself and the files directly in it ((OI)(NP): no subfolder inherits it),
# so the tray, which runs as the logged-in user, reads the port from the config. Not a grant on
# the config file itself: the service replaces that file on every save (a new file renamed over
# it), which would drop such a grant.
function Get-BopRootDacl([string]$Service, [switch]$UsersReadFiles, [string]$Admin = $BopBA) {
    $dacl = (Get-BopBaseDacl $Service $Admin) + (Get-BopModifyAces $Service)
    if ($UsersReadFiles) { $dacl += '(A;OINP;0x1200a9;;;BU)' }
    return $dacl
}
# <data root>\auth (HTTPS key, accounts, API token; src/private_dir.rs): as the data folder, no Users.
function Get-BopAuthDacl([string]$Service, [string]$Admin = $BopBA) {
    return (Get-BopBaseDacl $Service $Admin) + (Get-BopModifyAces $Service)
}
# <data root>\tools\hf (the Hugging Face token of hf-login; src/resources/hf_token.rs): $Service
# reads (the service never writes there, so no OWNER RIGHTS entry is needed).
function Get-BopTokenDacl([string]$Service, [string]$Admin = $BopBA) {
    $dacl = Get-BopBaseDacl $Service $Admin
    if ($Service -ne $BopSY -and $Service -ne 'SY') { $dacl += "(A;OICI;0x1200a9;;;$Service)" }
    return $dacl
}
# $Admin and SYSTEM full control.
function Get-BopBaseDacl([string]$Service, [string]$Admin) {
    return "D:PAI(A;OICI;FA;;;$Admin)(A;OICI;FA;;;SY)"
}
# $Service's entries on a folder it writes in (audit S1c M2): modify (0x1301bf) on everything
# inside, inherit-only, and on the folder itself the same without DELETE (0x1201bf), so the
# service can neither rename nor delete the data folder or auth and put another folder in their
# place. Neither entry has WRITE_DAC or WRITE_OWNER. Then OWNER RIGHTS (S-1-3-4) read-permissions
# only, inherited by everything: what the service creates is owned by its account (LocalService
# before S1d, and still under scripts\install_service.ps1 -Account LocalService), and an owner may
# otherwise always read and rewrite an object's DACL, which would let every service running as
# that account give itself the HTTPS key. Nothing of its
# own when $Service is SYSTEM (scripts\install_service.ps1 -Account LocalSystem), which Windows
# would merge with the entry above.
function Get-BopModifyAces([string]$Service) {
    if ($Service -eq $BopSY -or $Service -eq 'SY') { return '' }
    return "(A;OICIIO;0x1301bf;;;$Service)(A;;0x1201bf;;;$Service)(A;OICI;0x20000;;;OW)"
}

function Write-BopLine([string]$Text) {
    # The host: stdout of powershell.exe, which WixQuietExec copies into the MSI log line by line
    # (the information stream, 6, inside PowerShell).
    Write-Host $Text
}

# $Text on one line (exception messages carry line breaks).
function Get-BopOneLine([string]$Text) {
    return (($Text -split '\s+') -join ' ').Trim()
}

# An account's name for a message, else its SID.
function Get-BopName([string]$Sid) {
    try {
        return (New-Object System.Security.Principal.SecurityIdentifier($Sid)).Translate([System.Security.Principal.NTAccount]).Value
    } catch {
        return $Sid
    }
}

# The allow entries of $Sd's DACL as objects (Sid, Flags, Mask, InheritOnly), $null when the DACL
# holds an entry this rule does not understand (a compound or custom entry, an audit entry).
function Get-BopAllowAces($Sd) {
    $aces = @()
    foreach ($ace in $Sd.DiscretionaryAcl) {
        if (-not ($ace -is [System.Security.AccessControl.KnownAce])) { return $null }
        $q = $ace.AceQualifier
        if ($q -eq [System.Security.AccessControl.AceQualifier]::AccessDenied) { continue }
        if ($q -ne [System.Security.AccessControl.AceQualifier]::AccessAllowed) { return $null }
        $flags = [int]$ace.AceFlags -band 0x1F
        $aces += [pscustomobject]@{
            Sid         = $ace.SecurityIdentifier.Value
            Flags       = $flags
            Mask        = ([int64]$ace.AccessMask) -band 4294967295
            InheritOnly = (($flags -band 0x8) -ne 0)
        }
    }
    return , $aces
}

# Why the security descriptor $Sddl (owner and DACL) fails the rule; empty when it passes. Each
# reason completes "it ...". $Owners: who may own it; $Writers: who may hold any right beyond
# reading (inherit-only entries included: they reach what is created inside); -Protected: the DACL
# must not inherit from the folder above.
function Get-BopSddlProblems {
    param([string]$Sddl, [string[]]$Owners, [string[]]$Writers, [switch]$Protected)
    try {
        $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($Sddl)
    } catch {
        return @("has permissions that cannot be read ($(Get-BopOneLine $_.Exception.Message))")
    }
    $problems = @()
    $owner =if ($sd.Owner) { $sd.Owner.Value } else { '' }
    if ($Owners -notcontains $owner) {
        $who = if ($owner) { Get-BopName $owner } else { 'nobody' }
        $problems += "is owned by $who (only $(($Owners | ForEach-Object { Get-BopName $_ }) -join ' or ') may own it)"
    }
    $present = [System.Security.AccessControl.ControlFlags]::DiscretionaryAclPresent
    if ((($sd.ControlFlags -band $present) -eq 0) -or ($null -eq $sd.DiscretionaryAcl)) {
        return $problems + 'has no access list at all, so every account may change it (a NULL DACL, or a drive without permissions such as exFAT or FAT32)'
    }
    $isProtected = ($sd.ControlFlags -band [System.Security.AccessControl.ControlFlags]::DiscretionaryAclProtected) -ne 0
    if ($Protected -and -not $isProtected) {
        $problems += 'takes its permissions from the folder above it (its DACL is not protected)'
    }
    $aces = Get-BopAllowAces $sd
    if ($null -eq $aces) { return $problems + 'has a permission entry of a kind this setup does not accept' }
    $named = @()
    foreach ($a in $aces) {
        if ((($a.Mask -band (-bnot $BopReadOnly)) -ne 0) -and ($Writers -notcontains $a.Sid) -and ($named -notcontains $a.Sid)) {
            $named += $a.Sid
            $problems += "lets $(Get-BopName $a.Sid) change it (rights 0x$('{0:X}' -f $a.Mask))"
        }
    }
    return $problems
}

# Why the descriptor $Sddl of a folder lets someone outside $Trusted hold one of $Rights on it
# (entries that apply to the folder itself only; inherit-only entries do not), or own it when
# -Owner is given. Each reason completes "it ...". Used for the folders above a data folder.
function Get-BopRightsProblems {
    param([string]$Sddl, [string[]]$Trusted, [int64]$Rights, [string]$What, [switch]$Owner)
    try {
        $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($Sddl)
    } catch {
        return @("has permissions that cannot be read ($(Get-BopOneLine $_.Exception.Message))")
    }
    $problems = @()
    if ($Owner) {
        $o = if ($sd.Owner) { $sd.Owner.Value } else { '' }
        if ($Trusted -notcontains $o) {
            $who = if ($o) { Get-BopName $o } else { 'nobody' }
            $problems += "is owned by $who, who can always give itself the right to $What"
        }
    }
    $present = [System.Security.AccessControl.ControlFlags]::DiscretionaryAclPresent
    if ((($sd.ControlFlags -band $present) -eq 0) -or ($null -eq $sd.DiscretionaryAcl)) {
        return $problems + "has no access list at all, so every account may $What"
    }
    $aces = Get-BopAllowAces $sd
    if ($null -eq $aces) { return $problems + 'has a permission entry of a kind this setup does not accept' }
    $named = @()
    foreach ($a in $aces) {
        if ($a.InheritOnly) { continue }
        if ((($a.Mask -band $Rights) -ne 0) -and ($Trusted -notcontains $a.Sid) -and ($named -notcontains $a.Sid)) {
            $named += $a.Sid
            $problems += "lets $(Get-BopName $a.Sid) $What"
        }
    }
    return $problems
}

# True when the DACL of $Sddl holds exactly the allow entries of $Dacl (any order), no deny
# entries, and is protected. Owners are not compared.
function Test-BopSddlExact {
    param([string]$Sddl, [string]$Dacl)
    try {
        $have = New-Object System.Security.AccessControl.RawSecurityDescriptor($Sddl)
        $want = New-Object System.Security.AccessControl.RawSecurityDescriptor($Dacl)
    } catch {
        return $false
    }
    if ($null -eq $have.DiscretionaryAcl) { return $false }
    if (($have.ControlFlags -band [System.Security.AccessControl.ControlFlags]::DiscretionaryAclProtected) -eq 0) { return $false }
    $h = Get-BopAllowAces $have
    $w = Get-BopAllowAces $want
    if ($null -eq $h -or $null -eq $w) { return $false }
    if ($h.Count -ne $have.DiscretionaryAcl.Count) { return $false }
    $key = { param($a) "$($a.Sid)|$($a.Flags)|$($a.Mask)" }
    $hk = @($h | ForEach-Object { & $key $_ } | Sort-Object)
    $wk = @($w | ForEach-Object { & $key $_ } | Sort-Object)
    return (($hk -join ';') -ceq ($wk -join ';'))
}

# The attributes of $Path itself (a link's own, never its target's), $null when nothing is there.
function Get-BopAttributes([string]$Path) {
    try {
        return [System.IO.File]::GetAttributes($Path)
    } catch [System.IO.FileNotFoundException] {
        return $null
    } catch [System.IO.DirectoryNotFoundException] {
        return $null
    }
}

# Windows PowerShell 5.1 (.NET Framework) has DirectoryInfo.GetAccessControl / SetAccessControl
# and Directory.CreateDirectory(path, security); PowerShell 7 (.NET 5 and later) has them only as
# System.IO.FileSystemAclExtensions, which PowerShell does not call as extension methods.
$BopAclExtensions = 'System.IO.FileSystemAclExtensions' -as [type]

# The owner and DACL of the folder $Path itself as SDDL. GetAccessControl opens a junction or
# symbolic link itself, never its target (checked: a junction shows its own owner and DACL).
function Get-BopSddl([string]$Path) {
    $sections = [System.Security.AccessControl.AccessControlSections]'Owner, Access'
    $dir = New-Object System.IO.DirectoryInfo($Path)
    if ($BopAclExtensions) { $sec = $BopAclExtensions::GetAccessControl($dir, $sections) } else { $sec = $dir.GetAccessControl($sections) }
    return $sec.GetSecurityDescriptorSddlForm($sections)
}

# Whether the file $Path has more than one name (hard links). Every name of a file shares one
# security descriptor, so a permission written through a name in the data folder would change
# the file under its other names too, wherever they are. Read by path (Get-Item's LinkType), as
# the link checks are.
function Test-BopHardLinked([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    $type = $item.PSObject.Properties['LinkType']
    return [bool]($type -and $type.Value -eq 'HardLink')
}

# Every name of the file $Path (hard links) as full paths, through fsutil hardlink list (names
# relative to the volume: every name of a file is on its volume, so $Path's drive is theirs). A
# name the console code page cannot spell comes back with a ? and so names no folder in a
# comparison: such a file counts as having a name elsewhere (left alone, never reset). Throws when
# fsutil fails.
function Get-BopHardLinkNames([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path)
    $drive = [System.IO.Path]::GetPathRoot($full).TrimEnd('\')
    $psi = New-Object System.Diagnostics.ProcessStartInfo (Join-Path $env:SystemRoot 'System32\fsutil.exe')
    $psi.Arguments = 'hardlink list "' + $full + '"'
    $psi.UseShellExecute = $false
    $psi.CreateNoWindow = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [System.Text.Encoding]::GetEncoding([System.Globalization.CultureInfo]::CurrentCulture.TextInfo.OEMCodePage)
    $proc = [System.Diagnostics.Process]::Start($psi)
    $err = $proc.StandardError.ReadToEndAsync()
    $out = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    if ($proc.ExitCode -ne 0) { throw "fsutil hardlink list could not list the names of $full (exit $($proc.ExitCode)): $(Get-BopOneLine ($out + ' ' + $err.Result))" }
    return @($out -split "`r?`n" | Where-Object { $_.StartsWith('\') } | ForEach-Object { $drive + $_.TrimEnd() })
}

# The names of the file $Path outside the folder $Root: its other names when it has any (hard
# links) and one of them is not in $Root; empty for a file with one name. Every name shares the
# file's one security descriptor, so a permission written through the name in $Root would change
# the file under a name elsewhere too. By path, best effort, as the link checks are.
#
# fsutil names every folder by its long name, while $Root may be spelled with a short (8.3) one
# (C:\Users\RUNNER~1\...): when no name starts with $Root as given, its long spelling is the name
# of $Path itself less what follows $Root (the walk builds $Path from $Root and long names it
# listed), taken only when exactly one name ends that way; otherwise every name counts as outside.
function Get-BopNamesOutside([string]$Root, [string]$Path) {
    if (-not (Test-BopHardLinked $Path)) { return @() }
    $root = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $top = $root + '\'
    $names = @(Get-BopHardLinkNames $Path)
    if (@($names | Where-Object { $_.StartsWith($top, [System.StringComparison]::OrdinalIgnoreCase) }).Count -eq 0) {
        $full = [System.IO.Path]::GetFullPath($Path)
        if ($full.StartsWith($top, [System.StringComparison]::OrdinalIgnoreCase)) {
            $rel = $full.Substring($root.Length)
            $own = @($names | Where-Object { $_.EndsWith($rel, [System.StringComparison]::OrdinalIgnoreCase) })
            if ($own.Count -eq 1) { $top = $own[0].Substring(0, $own[0].Length - $rel.Length) + '\' }
        }
    }
    return @($names | Where-Object { -not $_.StartsWith($top, [System.StringComparison]::OrdinalIgnoreCase) })
}

function Test-BopLink([System.IO.FileAttributes]$Attributes) {
    return ($Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0
}

# Why the folder $Path fails the rule (see Get-BopSddlProblems); empty when it passes.
function Get-BopFolderProblems {
    param([string]$Path, [string[]]$Owners, [string[]]$Writers, [switch]$Protected)
    $a = Get-BopAttributes $Path
    if ($null -eq $a) { return @('does not exist') }
    if (Test-BopLink $a) { return @('is a link (a junction, symbolic link or other reparse point), so it may lead anywhere') }
    if (($a -band [System.IO.FileAttributes]::Directory) -eq 0) { return @('is a file, not a folder') }
    return @(Get-BopSddlProblems -Sddl (Get-BopSddl $Path) -Owners $Owners -Writers $Writers -Protected:$Protected)
}

# Why a folder above $Path lets someone outside $Trusted rename or delete $Path or a folder on the
# way to it, so as to put another folder in its place; empty when none does. Every folder from
# $Path's parent up to the drive root: no link, its entries for itself (the drive root's
# included) give nobody else delete-child; below the drive root also no delete / permission
# rights and an owner in $Trusted. Each reason is a sentence naming the folder.
function Get-BopAncestorProblems {
    param([string]$Path, [string[]]$Trusted)
    $problems = @()
    $child = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    while ($true) {
        $parent = [System.IO.Path]::GetDirectoryName($child)
        if (-not $parent) { break }
        $isDriveRoot = -not [System.IO.Path]::GetDirectoryName($parent)
        $a = Get-BopAttributes $parent
        if ($null -eq $a) { $problems += "$parent does not exist"; break }
        if (Test-BopLink $a) { $problems += "$parent is a link (a junction or symbolic link)"; break }
        $sddl = Get-BopSddl $parent
        foreach ($p in @(Get-BopRightsProblems -Sddl $sddl -Trusted $Trusted -Rights $BopDeleteChild -What "rename or delete $child")) {
            $problems += "$parent $p"
        }
        if ($isDriveRoot) { break }
        foreach ($p in @(Get-BopRightsProblems -Sddl $sddl -Trusted $Trusted -Rights $BopDeleteSelf -What "rename or delete it" -Owner)) {
            $problems += "$parent $p"
        }
        $child = $parent
    }
    return $problems
}

# Make the folder $Path with the security descriptor $Sddl (owner and protected DACL) in one call:
# no instant without them. Does nothing on an existing folder (CreateDirectory does not fail on
# one), so the caller checks the result. Full Language only.
function New-BopProtectedFolder([string]$Path, [string]$Sddl) {
    $sec = New-Object System.Security.AccessControl.DirectorySecurity
    $sec.SetSecurityDescriptorSddlForm($Sddl)
    if ($BopAclExtensions) {
        $BopAclExtensions::Create((New-Object System.IO.DirectoryInfo($Path)), $sec)
    } else {
        [void][System.IO.Directory]::CreateDirectory($Path, $sec)
    }
}

# Set the DACL of the folder $Path to $Dacl (protected; the owner is kept). Windows passes the
# change on to what inherits from it below (links are not followed; a folder with a protected DACL
# keeps its own). Only for a folder this rule already accepted, which no account outside the rule
# can swap (LocalService, one of its writers, could: see Invoke-BopMsiRemove).
function Set-BopDacl([string]$Path, [string]$Dacl) {
    $sec = New-Object System.Security.AccessControl.DirectorySecurity
    $sec.SetSecurityDescriptorSddlForm($Dacl, [System.Security.AccessControl.AccessControlSections]::Access)
    $dir = New-Object System.IO.DirectoryInfo($Path)
    if ($BopAclExtensions) { $BopAclExtensions::SetAccessControl($dir, $sec) } else { $dir.SetAccessControl($sec) }
}

# Throws when $Path, or a folder between $Root and it, is a link (a junction, symbolic link or
# other reparse point) or not a folder: run right before each permission write (audit S1c L4),
# so a folder the service's account swapped for a link after the checks above is refused instead
# of having the write follow it. Path-based, so a swap in the moment between this check and the
# write is not caught; only that account could make it (see Set-BopDacl).
function Assert-BopNoLink([string]$Root, [string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    $top = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $steps = @($full)
    $d = $full
    while ($d.Length -gt $top.Length -and $d.StartsWith($top + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        $d = [System.IO.Path]::GetDirectoryName($d)
        $steps += $d
    }
    foreach ($s in $steps) {
        $a = Get-BopAttributes $s
        if ($null -eq $a) { throw "$s is gone; run setup again." }
        if (Test-BopLink $a) { throw "$s is a link (a junction or symbolic link); remove the link and run setup again." }
        if (($a -band [System.IO.FileAttributes]::Directory) -eq 0) { throw "$s is a file, not a folder; remove it and run setup again." }
    }
}

# A folder below an accepted data folder $Root: made with $Dacl when missing and -Create, else
# given exactly $Dacl unless it has it already. Only Administrators, SYSTEM and the service could
# have made it, so its owner is not checked; a link there or above it (up to $Root) is refused
# (exception), also right before the write.
function Initialize-BopSubfolder([string]$Root, [string]$Path, [string]$Dacl, [string]$Owner, [switch]$Create) {
    $a = Get-BopAttributes $Path
    if ($null -eq $a) {
        if (-not $Create) { return }
        Assert-BopNoLink $Root ([System.IO.Path]::GetDirectoryName($Path))
        New-BopProtectedFolder $Path "O:$Owner$Dacl"
    }
    Assert-BopNoLink $Root $Path
    if (-not (Test-BopSddlExact -Sddl (Get-BopSddl $Path) -Dacl $Dacl)) {
        Assert-BopNoLink $Root $Path
        Set-BopDacl $Path $Dacl
        Write-BopLine "Blue Onyx Prism data folder: set the permissions of $Path."
    }
    Assert-BopNoLink $Root $Path
    if (-not (Test-BopSddlExact -Sddl (Get-BopSddl $Path) -Dacl $Dacl)) { throw "$Path does not have the permissions setup gave it." }
}

# What an S1b data folder's service made for LocalService itself (audit S1c S2), which the new
# root DACL does not reach: Windows passes a DACL on only to entries that inherit, and replaces
# only the inherited entries there. A folder the S1b service gave a protected DACL of its own
# (training: LocalService full control) and a file with explicit copies of its folder's entries
# (the config, written anew on every save: LocalService modify) would keep LocalService's access,
# which every service running as LocalService shares. And under S1b every LocalService process
# could rewrite the DACL of what the service made (WRITE_DAC as its owner, LocalService), so any
# explicit entry below the root may be one it planted (Everyone full control, its own service
# SID), and a NULL DACL too. So, below an accepted $Root whose DACL still names LocalService,
# every file and folder with an explicit entry, a protected DACL or a NULL DACL is reset as
# `icacls /reset` would: no explicit entry, inheriting again. Never auth and tools\hf themselves
# (setup gives them exact DACLs next); what is in them is walked. Links (junctions, symbolic
# links, other reparse points) are never entered or changed, only counted; before each write the
# entry and every folder up to $Root are checked again (Assert-BopNoLink). Run before the root's
# DACL is replaced, so a setup that stops before that point walks again next time.
#
# What stays open, on a pre-release S1b install only: the check before each write is by path, so
# a LocalService process that swaps a folder for a link in the moment between the check and the
# write could have the write follow it (handle-based writes are follow-up S1d); and until the root
# DACL's propagation reaches each entry after the walk, entries that inherit the old LocalService
# entry keep it. An entry the walk cannot read or change is left and named in a WARNING line of
# the MSI log (setup goes on: one unreadable file must not block the upgrade); the root is then
# rewritten without LocalService, so no later setup walks again and the line says how to reset it
# by hand. None of this applies to a data folder made by this version, which never names
# LocalService.
function Reset-BopLocalServiceEntry([string]$Root, [string]$Path, [bool]$IsDir) {
    $sections = [System.Security.AccessControl.AccessControlSections]'Owner, Access'
    if ($IsDir) { $item = New-Object System.IO.DirectoryInfo($Path) } else { $item = New-Object System.IO.FileInfo($Path) }
    if ($BopAclExtensions) { $sec = $BopAclExtensions::GetAccessControl($item, $sections) } else { $sec = $item.GetAccessControl($sections) }
    $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($sec.GetSecurityDescriptorSddlForm($sections))
    $present = ($sd.ControlFlags -band [System.Security.AccessControl.ControlFlags]::DiscretionaryAclPresent) -ne 0
    $protected = ($sd.ControlFlags -band [System.Security.AccessControl.ControlFlags]::DiscretionaryAclProtected) -ne 0
    $reset = $protected -or -not $present -or ($null -eq $sd.DiscretionaryAcl)
    if (-not $reset) {
        foreach ($ace in $sd.DiscretionaryAcl) {
            if (-not $ace.IsInherited) { $reset = $true; break }
        }
    }
    if (-not $reset) { return $false }
    # No explicit entry and not protected: Windows fills in what the folder above passes on.
    if ($IsDir) { $new = New-Object System.Security.AccessControl.DirectorySecurity } else { $new = New-Object System.Security.AccessControl.FileSecurity }
    $new.SetSecurityDescriptorSddlForm('D:AI', [System.Security.AccessControl.AccessControlSections]::Access)
    # Right before the write: the entry is still no link, nor is any folder up to $Root.
    if ($IsDir) {
        Assert-BopNoLink $Root $Path
    } else {
        Assert-BopNoLink $Root ([System.IO.Path]::GetDirectoryName($Path))
        $a = Get-BopAttributes $Path
        if ($null -eq $a -or (Test-BopLink $a) -or ($a -band [System.IO.FileAttributes]::Directory) -ne 0) { throw "$Path changed while setup read it" }
        $elsewhere = @(Get-BopNamesOutside $Root $Path)
        if ($elsewhere.Count -gt 0) {
            $ex = New-Object System.InvalidOperationException("it has another name outside $Root ($($elsewhere[0])), a hard link sharing its permissions: left as it is")
            $ex.Data['BopOutside'] = $elsewhere[0]
            throw $ex
        }
    }
    if ($BopAclExtensions) { $BopAclExtensions::SetAccessControl($item, $new) } else { $item.SetAccessControl($new) }
    return $true
}

function Reset-BopLocalServiceBelow([string]$Root) {
    $top = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $own = @((Join-Path $top 'auth'), (Join-Path $top 'tools\hf'))
    $changed = 0
    $links = 0
    $failed = New-Object System.Collections.Generic.List[string]
    $outside = New-Object System.Collections.Generic.List[string]
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($top)
    while ($stack.Count -gt 0) {
        $dir = $stack.Pop()
        try {
            Assert-BopNoLink $top $dir
            $entries = @([System.IO.Directory]::EnumerateFileSystemEntries($dir))
        } catch {
            $failed.Add("$dir ($(Get-BopOneLine $_.Exception.Message))")
            continue
        }
        foreach ($e in $entries) {
            try {
                $a = Get-BopAttributes $e
                if ($null -eq $a) { continue }
                if (Test-BopLink $a) { $links++; continue }
                $isDir = ($a -band [System.IO.FileAttributes]::Directory) -ne 0
                if ($isDir) { $stack.Push($e) }
                # A file with names elsewhere is looked at only when it needs a reset (in
                # Reset-BopLocalServiceEntry): the app makes hard links inside the data folder
                # itself (training runs, review exports), which inherit and need none.
                if ($own -contains $e) { continue }
                if (Reset-BopLocalServiceEntry $top $e $isDir) { $changed++ }
            } catch {
                if ($_.Exception.Data.Contains('BopOutside')) {
                    $outside.Add("$e (also $($_.Exception.Data['BopOutside']))")
                } else {
                    $failed.Add("$e ($(Get-BopOneLine $_.Exception.Message))")
                }
            }
        }
    }
    if ($changed -gt 0) { Write-BopLine "Blue Onyx Prism data folder: reset the permissions of $changed files and folders in $top (explicit entries an earlier version's service could have set removed; they now inherit the data folder's)." }
    if ($links -gt 0) { Write-BopLine "Blue Onyx Prism data folder: left $links links in $top as they are (never followed)." }
    if ($failed.Count -gt 0) {
        # One WARNING line per entry, so the MSI log names every one (smoke-test.ps1 fails on any).
        foreach ($f in $failed) {
            Write-BopLine "Blue Onyx Prism data folder WARNING: could not reset the permissions of $f; it may still let LocalService or another account in. Reset it as administrator: icacls `"<path>`" /reset"
        }
    }
    if ($outside.Count -gt 0) {
        # One line for all of them (smoke-test.ps1 fails on any WARNING line): a reset would have
        # changed each file under its name outside the data folder too.
        $shown = @($outside | Select-Object -First 5) -join '; '
        $more = if ($outside.Count -gt 5) { "; and $($outside.Count - 5) more" } else { '' }
        Write-BopLine "Blue Onyx Prism data folder WARNING: left the permissions of $($outside.Count) files in $top as they are: each also has a name outside it (a hard link sharing its permissions, which a reset would change there too): $shown$more. Replace each with a plain copy (copy it elsewhere, delete it, copy it back), then run setup again."
    }
}

# The SID of the virtual account NT SERVICE\<Name>: S-1-5-80- and the SHA-1 of the upper-case
# name (UTF-16LE) as five little-endian 32-bit numbers. Known before the service exists, so a
# check can name it before anything is changed. (TrustedInstaller gives $BopTI.)
function Get-BopServiceSid([string]$Name) {
    $sha = [System.Security.Cryptography.SHA1]::Create()
    try {
        $hash = $sha.ComputeHash([System.Text.Encoding]::Unicode.GetBytes($Name.ToUpperInvariant()))
    } finally {
        $sha.Dispose()
    }
    $parts = for ($i = 0; $i -lt 20; $i += 4) { [System.BitConverter]::ToUInt32($hash, $i) }
    return 'S-1-5-80-' + ($parts -join '-')
}

# Why $Path is not a plain drive path, $null when it is (audit S1c S4). Every rule here compares
# names after GetFullPath, so only the form those comparisons understand passes: a drive letter,
# ':\', then names without another ':'. Refused: \\?\ and \\.\ (device paths: no normalization,
# so a name rule cannot see what they name), \??\ (the NT object namespace), UNC paths, and a ':'
# after the drive (an NTFS stream such as C:\ProgramData::$INDEX_ALLOCATION\Vendor opens the
# folder C:\ProgramData\Vendor, while its text is not "in" ProgramData; PowerShell 7's
# GetFullPath accepts it). A path GetFullPath cannot read is refused too, and so is one that
# starts with a single \ or / (\ProgramData\x): it names a folder on the drive of whichever
# program reads it (this script resolves it against its own process's drive, the service
# against its exe's), so a check here could pass one folder while the service uses another.
function Get-BopPathProblem([string]$Path) {
    if (-not $Path) { return 'is empty' }
    # A space at either end is trimmed by some readers and kept by others; a control character
    # is no part of a folder name anyone means.
    if ($Path -match '[\x00-\x1f\x7f]') { return 'has a control character (a tab, a line break or another unprintable character); name the folder as a plain drive path such as D:\BlueOnyxPrism' }
    if ($Path -ne $Path.Trim()) { return 'starts or ends with a space; name the folder without it, such as D:\BlueOnyxPrism' }
    # Windows reads / as \: the prefixes are compared on that spelling, so a mixed one such as
    # /\?\ is named for what it is.
    $slashed = $Path.Replace('/', '\')
    foreach ($prefix in @('\\?\', '\\.\', '\??\')) {
        if ($slashed.StartsWith($prefix)) { return "is a device or object path ($prefix...); name the folder as a plain drive path such as D:\BlueOnyxPrism" }
    }
    # \name and /name are relative to the current drive, which differs between processes.
    if ($slashed -match '^\\(?!\\)') { return "is relative to the current drive (a leading \ or / without a drive letter names a folder on the drive of whichever program reads it); name the full path with its drive, such as D:\BlueOnyxPrism" }
    # C:name is relative to the drive's current folder, which differs between processes.
    if ($Path -match '^[A-Za-z]:(?![\\/])') { return "is relative to a drive's current folder; name the full path, such as D:\BlueOnyxPrism" }
    # Checked on the text as given: Windows PowerShell's GetFullPath throws on it, PowerShell 7's keeps it.
    $afterDrive = if ($Path -match '^[A-Za-z]:') { $Path.Substring(2) } else { $Path }
    if ($afterDrive.Contains(':')) { return "has a ':' after the drive letter (an NTFS stream name such as ::`$INDEX_ALLOCATION names another folder than its text shows)" }
    try {
        $full = [System.IO.Path]::GetFullPath($Path)
    } catch {
        return "is not a path Windows can read as a folder ($(Get-BopOneLine $_.Exception.Message))"
    }
    if ($full.StartsWith('\\')) { return "is a network path; use a folder on a local NTFS drive" }
    if ($full -notmatch '^[A-Za-z]:\\') { return "is not a plain drive path (a letter, ':\', then folder names)" }
    if ($full.Substring(2).Contains(':')) { return "has a ':' after the drive letter (an NTFS stream name such as ::`$INDEX_ALLOCATION names another folder than its text shows)" }
    return $null
}

# Why the folder $Path cannot hold a data folder because of its volume, $null when it can: a
# local NTFS or ReFS volume only (no network path; exFAT and FAT keep no permissions at all).
# A path that is not a plain drive path is refused first (Get-BopPathProblem).
function Get-BopVolumeProblem([string]$Path) {
    $why = Get-BopPathProblem $Path
    if ($why) { return "$Path $why" }
    $full = [System.IO.Path]::GetFullPath($Path)
    if ($full.StartsWith('\\')) { return "$full is a network path; use a folder on a local NTFS drive" }
    $root = [System.IO.Path]::GetPathRoot($full)
    try {
        $drive = New-Object System.IO.DriveInfo($root)
        $format = $drive.DriveFormat
        $type = $drive.DriveType
    } catch {
        return "the drive of $full ($root) cannot be read: $(Get-BopOneLine $_.Exception.Message)"
    }
    if ($type -ne [System.IO.DriveType]::Fixed) { return "$full is on a $type drive ($root); use a folder on a local NTFS drive" }
    if ($format -ne 'NTFS' -and $format -ne 'ReFS') { return "$full is on a drive formatted $format ($root), which keeps no permissions; use a folder on an NTFS drive" }
    return $null
}

# The SIDs of the user accounts in the local Administrators group, and the caller's own when it is
# an administrator. Folders and files an elevated administrator makes are owned by that account,
# not by Administrators, on client Windows ("Object creator", the default of "System objects:
# Default owner for objects created by members of the Administrators group").
function Get-BopAdminAccounts {
    $sids = @()
    try {
        $sids += @(Get-LocalGroupMember -SID $BopBA -ErrorAction Stop | Where-Object { $_.SID } | ForEach-Object { $_.SID.Value })
    } catch {
        # Get-LocalGroupMember fails on a group with an orphaned member; the caller is enough then.
    }
    $me = [System.Security.Principal.WindowsIdentity]::GetCurrent()
    if ((New-Object System.Security.Principal.WindowsPrincipal($me)).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)) {
        $sids += $me.User.Value
    }
    return @($sids | Select-Object -Unique)
}

function Assert-BopFullLanguage {
    if ($ExecutionContext.SessionState.LanguageMode -ne 'FullLanguage') {
        throw "Windows PowerShell runs in $($ExecutionContext.SessionState.LanguageMode) mode on this PC (an application control policy such as WDAC or AppLocker), and that mode can neither check a folder's permissions nor make a folder with them in one step. Allow Windows PowerShell to run this setup in Full Language mode (ask whoever manages the policy), then run setup again."
    }
}

$BopUpgradeHelp = 'See "Upgrading from 0.2.0 or earlier" in the README (https://github.com/patrickgods1/blue-onyx-prism#upgrading-from-020-or-earlier): stop the service, rename the folder (for example to BlueOnyxPrism.old) and run setup again. Then set your settings again instead of copying the config back, and let models download again.'

# Two paths are the same folder (case, a trailing \ and . / .. aside).
function Test-BopSamePath([string]$A, [string]$B) {
    return [System.IO.Path]::GetFullPath($A).TrimEnd('\') -ieq [System.IO.Path]::GetFullPath($B).TrimEnd('\')
}

# The MSI's step (-BopMode): -Root and -ProgramFolder are the folders Windows Installer resolved
# ([DATADIR], the service's config folder, and [ProgramFiles64Folder]Blue Onyx Prism), which a
# DATADIR=, CommonAppDataFolder= or ProgramFiles64Folder= on the msiexec command line would move. They must
# be the folders Windows knows, or setup would check and protect one folder while the service uses
# another (or skip the program folder's check because that folder does not exist), and this script
# must run from <program folder>\scripts. Why not, completing "setup ...", else $null.
# -AnyFolders (tests: folders of their own) skips only the comparison with the known folders.
function Get-BopMsiFolderProblem([string]$Root, [string]$ProgramFolder, [string]$ScriptFolder, [switch]$AnyFolders) {
    if (-not $Root -or -not $ProgramFolder) { return 'was not told which data folder and program folder to use (-BopRoot, -BopProgramFolder)' }
    if (-not $AnyFolders) {
        $known = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'BlueOnyxPrism'
        if (-not (Test-BopSamePath $Root $known)) { return "was given the data folder $Root, not $known (was DATADIR or CommonAppDataFolder set on the msiexec command line?)" }
        $known = Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'Blue Onyx Prism'
        if (-not (Test-BopSamePath $ProgramFolder $known)) { return "was given the program folder $ProgramFolder, not $known (was ProgramFiles64Folder set on the msiexec command line?)" }
    }
    $scripts = Join-Path $ProgramFolder 'scripts'
    if (-not $ScriptFolder) { return "runs its check from a folder it cannot name (no PSScriptRoot), not from $scripts" }
    if (-not (Test-BopSamePath $ScriptFolder $scripts)) { return "runs its check from $ScriptFolder, not from $scripts" }
    return $null
}

# MSI, install / repair / upgrade (deferred, as SYSTEM): check the program folder and the data
# folder, make the data folder when missing, give it, auth and tools\hf their DACLs. 0 when done,
# 1 when setup must stop (the MSI then rolls back). -Root, -ProgramFolder, -Owner (the owner a new
# folder gets), -Owners (who may own the data folder), -Trusted (who else may own or change the
# program folder and the folders above the data folder, not the data folder itself) and -Admin
# (the account in Administrators' place in the DACLs) exist for the tests, which run without
# administrator rights; the MSI passes none. -MsiStep (the MSI's step, with -ScriptFolder: where
# this script runs from, empty when that is unknown) checks -Root, -ProgramFolder and -ScriptFolder
# first, and an empty one fails (Get-BopMsiFolderProblem; -AnyFolders for the tests).
function Invoke-BopMsiInstall {
    param([string]$Root = '', [string]$ProgramFolder = '', [string]$Owner = $BopBA, [string[]]$Owners = @($BopBA, $BopSY), [string[]]$Trusted = @(), [string]$Admin = $BopBA,
        [switch]$MsiStep, [string]$ScriptFolder = '', [switch]$AnyFolders)
    try {
        # First, and the defaults inside the try: in Constrained Language a .NET call would end
        # the script with no message of ours.
        Assert-BopFullLanguage
        if ($MsiStep) {
            $why = Get-BopMsiFolderProblem $Root $ProgramFolder $ScriptFolder -AnyFolders:$AnyFolders
            if ($why) {
                Write-BopLine "Blue Onyx Prism setup stopped: setup $why. Setup changed nothing."
                return 1
            }
        }
        if (-not $Root) { $Root = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'BlueOnyxPrism' }
        if (-not $ProgramFolder) { $ProgramFolder = Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'Blue Onyx Prism' }
        foreach ($f in @($Root, $ProgramFolder)) {
            $why = Get-BopPathProblem $f
            if ($why) {
                Write-BopLine "Blue Onyx Prism setup stopped: $f $why. Setup changed nothing."
                return 1
            }
        }
        $trusted = @($BopBA, $BopSY, $BopTI) + $Owners + $Trusted
        # The program folder: the service exe and the preshutdown custom action run from it.
        if ($null -ne (Get-BopAttributes $ProgramFolder)) {
            $p = @(Get-BopFolderProblems -Path $ProgramFolder -Owners $trusted -Writers ($trusted + $BopCO))
            if ($p.Count -gt 0) {
                Write-BopLine "Blue Onyx Prism setup stopped: the program folder $ProgramFolder cannot be used safely: it $($p -join '; it '). Setup changed nothing. Delete that folder (or give it the permissions of C:\Program Files) and run setup again."
                return 1
            }
        }
        $p = @(Get-BopAncestorProblems -Path $Root -Trusted $trusted)
        if ($p.Count -gt 0) {
            Write-BopLine "Blue Onyx Prism setup stopped: $Root cannot be used safely, because another account could replace it: $($p -join '; '). Setup changed nothing."
            return 1
        }
        $made = $false
        if ($null -eq (Get-BopAttributes $Root)) {
            New-BopProtectedFolder $Root ("O:$Owner" + (Get-BopRootDacl $BopSvc -UsersReadFiles -Admin $Admin))
            $made = $true
        }
        # LocalService too: a folder setup gave LocalService (an MSI from before the service had
        # a SID of its own) is accepted, and then gets the DACLs below, which name only the
        # service's SID: Windows passes them on to everything that inherits them.
        $writers = @($Admin, $BopSY, $BopSvc, $BopLS)
        $p = @(Get-BopFolderProblems -Path $Root -Owners $Owners -Writers $writers -Protected)
        if ($p.Count -gt 0) {
            if ($made) {
                Write-BopLine "Blue Onyx Prism setup stopped: $Root was made by another account at the moment setup made it, so it cannot be used safely: it $($p -join '; it '). Setup changed nothing in it. Delete it in an elevated PowerShell (Remove-Item -LiteralPath '$Root' -Recurse -Force) and run setup again."
            } else {
                Write-BopLine "Blue Onyx Prism setup stopped: $Root cannot be used safely: it $($p -join '; it '). Setup changed nothing in it. A folder like this was made by version 0.2.0 or earlier, or by another account before setup, and other local accounts may have put files in it that the service would load. $BopUpgradeHelp"
            }
            return 1
        }
        $rootDacl = Get-BopRootDacl $BopSvc -UsersReadFiles -Admin $Admin
        $rootSddl = Get-BopSddl $Root
        if ($rootSddl -match ";(LS|$BopLS)\)") { Reset-BopLocalServiceBelow $Root }
        if (-not (Test-BopSddlExact -Sddl $rootSddl -Dacl $rootDacl)) {
            Assert-BopNoLink $Root $Root
            Set-BopDacl $Root $rootDacl
            Write-BopLine "Blue Onyx Prism data folder: set the permissions of $Root."
        }
        Initialize-BopSubfolder $Root (Join-Path $Root 'auth') (Get-BopAuthDacl $BopSvc -Admin $Admin) $Owner -Create
        Initialize-BopSubfolder $Root (Join-Path $Root 'tools\hf') (Get-BopTokenDacl $BopSvc -Admin $Admin) $Owner
        # Again, now that auth is in it: a folder with something in it cannot become a junction,
        # and nobody but Administrators, SYSTEM and the service can change it from here on.
        $p = @(Get-BopFolderProblems -Path $Root -Owners $Owners -Writers $writers -Protected)
        if ($p.Count -gt 0 -or -not (Test-BopSddlExact -Sddl (Get-BopSddl $Root) -Dacl $rootDacl)) {
            Write-BopLine "Blue Onyx Prism setup stopped: $Root changed while setup prepared it: it $(($p + 'does not have the permissions setup gave it') -join '; it '). Delete it in an elevated PowerShell (Remove-Item -LiteralPath '$Root' -Recurse -Force) and run setup again."
            return 1
        }
        $how = if ($made) { 'made' } else { 'kept' }
        Write-BopLine "Blue Onyx Prism data folder: $Root $how; owner, permissions, auth and tools\hf checked."
        return 0
    } catch {
        Write-BopLine "Blue Onyx Prism setup stopped: checking the data folder $Root failed: $(Get-BopOneLine $_.Exception.Message)"
        return 1
    }
}

# MSI, uninstall with REMOVEDATA=1 (deferred, as SYSTEM): delete the data folder, but only one
# that passes the rule; any other is left where it is, with a line in the log (never a failure:
# an uninstall does not stop over the data folder). -MsiStep, -ScriptFolder, -ProgramFolder,
# -AnyFolders: as for Invoke-BopMsiInstall. -ServiceExe (the tests) is the exe that deletes it,
# by default <ProgramFolder>\blue-onyx-prism-service.exe.
#
# The rule's writers include the service's account, which may rename and create anything in the
# folder: while the folder is deleted, a process of that account could swap a subfolder for a
# junction, a symbolic link or a mount point. A delete that works by path (rd /s, which the MSI
# used before) would enter it and delete the link's target as SYSTEM. So the delete is
# blue-onyx-prism-service.exe --remove-data-folder, which opens every entry by handle relative to
# its parent and deletes a link as the link, never entering it (Rust's std::fs::remove_dir_all;
# tests/it/remove_data_folder.rs races it, and smoke-test.ps1 with an account of fewer rights).
# Never rd as a fallback: without the exe the folder stays.
function Invoke-BopMsiRemove {
    param([string]$Root = '', [string[]]$Owners = @($BopBA, $BopSY), [string]$Admin = $BopBA,
        [string]$ProgramFolder = '', [switch]$MsiStep, [string]$ScriptFolder = '', [switch]$AnyFolders,
        [string]$ServiceExe = '')
    try {
        Assert-BopFullLanguage
        if ($MsiStep) {
            $why = Get-BopMsiFolderProblem $Root $ProgramFolder $ScriptFolder -AnyFolders:$AnyFolders
            if ($why) {
                Write-BopLine "Blue Onyx Prism uninstall left the data folder in place: setup $why."
                return 0
            }
        }
        if (-not $Root) { $Root = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'BlueOnyxPrism' }
        $why = Get-BopPathProblem $Root
        if ($why) {
            Write-BopLine "Blue Onyx Prism uninstall left the data folder in place: $Root $why."
            return 0
        }
        if ($null -eq (Get-BopAttributes $Root)) {
            Write-BopLine "Blue Onyx Prism data folder: $Root does not exist; nothing to delete."
            return 0
        }
        $p = @(Get-BopFolderProblems -Path $Root -Owners $Owners -Writers @($Admin, $BopSY, $BopSvc, $BopLS) -Protected)
        if ($p.Count -gt 0) {
            Write-BopLine "Blue Onyx Prism uninstall left $Root in place: it $($p -join '; it '). Delete it by hand if it is yours."
            return 0
        }
        if (-not $ServiceExe -and $ProgramFolder) { $ServiceExe = Join-Path $ProgramFolder 'blue-onyx-prism-service.exe' }
        if (-not $ServiceExe -or -not (Test-Path -LiteralPath $ServiceExe -PathType Leaf)) {
            Write-BopLine "Blue Onyx Prism uninstall left $Root in place: the program's blue-onyx-prism-service.exe ($ServiceExe), which deletes it, is missing. Delete it by hand if it is yours."
            return 0
        }
        # Without a trailing \ (Windows PowerShell would quote "X:\a b\" so the exe read a ").
        $arg = $Root
        if ($arg.Length -gt 3) { $arg = $arg.TrimEnd('\') }
        # stdout only: under ErrorActionPreference Stop, Windows PowerShell turns a native
        # program's stderr line into a terminating error.
        $lines = @(& $ServiceExe '--remove-data-folder' $arg)
        $code = $LASTEXITCODE
        foreach ($line in $lines) { if ("$line".Trim()) { Write-BopLine "$line".Trim() } }
        if ($null -ne (Get-BopAttributes $Root)) {
            Write-BopLine "Blue Onyx Prism uninstall could not delete all of $Root (blue-onyx-prism-service.exe --remove-data-folder exit $code). Delete the rest by hand."
        }
        return 0
    } catch {
        Write-BopLine "Blue Onyx Prism uninstall left the data folder $Root in place: $(Get-BopOneLine $_.Exception.Message)"
        return 0
    }
}

if ($BopMode) {
    # -Root, -ProgramFolder and the script's folder as given, empty included: Get-BopMsiFolderProblem
    # refuses an empty one (no PSScriptRoot: run from text, not from a file). The MSI's [DATADIR]
    # ends with a backslash, dropped here (not from a drive root, which is no data folder anyway).
    if ($BopRoot.Length -gt 3) { $BopRoot = $BopRoot.TrimEnd('\') }
    $bopArgs = @{ MsiStep = $true; Root = $BopRoot; ProgramFolder = $BopProgramFolder; ScriptFolder = $PSScriptRoot; AnyFolders = $BopAnyFolders.IsPresent }
    if ($BopOwners.Count -gt 0) { $bopArgs.Owners = $BopOwners }
    if ($BopAdmin) { $bopArgs.Admin = $BopAdmin }
    if ($BopMode -eq 'Remove') { exit (Invoke-BopMsiRemove @bopArgs) }
    if ($BopOwner) { $bopArgs.Owner = $BopOwner }
    exit (Invoke-BopMsiInstall @bopArgs)
}
