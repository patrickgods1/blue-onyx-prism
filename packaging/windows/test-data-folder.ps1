<#
.SYNOPSIS
    Tests of scripts\data_folder.ps1 that need no administrator rights: the rule over SDDL text,
    and the MSI's install / remove entry points on temporary folders (owned by the account running
    this, which stands in for Administrators). Run by tests/it/data_folder_script.rs; prints one
    line per check and "all ok" at the end, exits 1 on the first failure. The elevated cases
    (owners that are not the runner, ProgramData itself, the MSI) are in smoke-test.ps1.
.PARAMETER Base
    An empty temporary folder to work in (the caller deletes it).
.PARAMETER ServiceExe
    blue-onyx-prism-service.exe, which deletes an accepted data folder (--remove-data-folder).
.PARAMETER NamedBase
    A folder that does not exist yet, outside every user profile and system folder (the caller
    names one straight under the system drive and deletes it): the folders install_service.ps1
    -CheckOnly accepts in the config live there, since anything in a profile (as $Base is) is
    refused by name. Made only when the -CheckOnly cases run.
#>
param([Parameter(Mandatory)][string]$Base, [Parameter(Mandatory)][string]$ServiceExe, [Parameter(Mandatory)][string]$NamedBase)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\data_folder.ps1'
. $script

function Check([bool]$Ok, [string]$What) {
    if (-not $Ok) { Write-Output "FAILED: $What"; exit 1 }
    Write-Output "ok: $What"
}

$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rootDacl = Get-BopRootDacl $BopSvc -UsersReadFiles
$owners = @($BopBA, $BopSY)
$writers = @($BopBA, $BopSY, $BopSvc, $BopLS)
function Problems([string]$Sddl, [switch]$Protected) {
    return @(Get-BopSddlProblems -Sddl $Sddl -Owners $owners -Writers $writers -Protected:$Protected)
}

# --- The rule over SDDL text ------------------------------------------------------------------
Check (@(Problems ("O:BA" + $rootDacl) -Protected).Count -eq 0) 'a root as the MSI makes it passes'
Check (Test-BopSddlExact -Sddl ("O:BA" + $rootDacl) -Dacl $rootDacl) 'and is exact'
$reordered = 'O:SYD:PAI(A;OINP;0x1200a9;;;BU)(A;OICI;RC;;;OW)(A;;0x1201bf;;;S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847)(A;OICIIO;0x1301bf;;;S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)'
Check (Test-BopSddlExact -Sddl $reordered -Dacl $rootDacl) 'the order of the entries does not matter'
# S1c M2: the service by its own SID, never LocalService; modify inside, the root itself without
# DELETE, OWNER RIGHTS read-permissions only (what the service creates is owned by LocalService).
Check ($rootDacl -eq 'D:PAI(A;OICI;FA;;;S-1-5-32-544)(A;OICI;FA;;;SY)(A;OICIIO;0x1301bf;;;S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847)(A;;0x1201bf;;;S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847)(A;OICI;0x20000;;;OW)(A;OINP;0x1200a9;;;BU)') "the root DACL names the service's SID ($rootDacl)"
Check ($rootDacl -notmatch ';LS\)') 'and not LocalService'
# What the MSI of S1b left: LocalService modify, Users read the files in the root.
$s1bRoot = 'O:BAD:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OINP;0x1200a9;;;BU)'
Check (@(Problems $s1bRoot -Protected).Count -eq 0) 'a root of the S1b MSI passes'
Check (-not (Test-BopSddlExact -Sddl $s1bRoot -Dacl $rootDacl)) 'but is not exact (LocalService, not the service SID)'
# What the MSI of main before this change left: mkdir as SYSTEM, then icacls with Users (OI)(CI)RX.
$mainRoot = 'O:SYD:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OICI;0x1200a9;;;BU)'
Check (@(Problems $mainRoot -Protected).Count -eq 0) 'a root protected by an earlier MSI passes'
Check (-not (Test-BopSddlExact -Sddl $mainRoot -Dacl $rootDacl)) 'but is not exact (Users read every subfolder)'
# 0.1.0 / 0.2.0: CreateFolder with util:PermissionEx, merged into ProgramData's inherited entries.
$v020 = 'O:SYD:AI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OICIID;FA;;;SY)(A;OICIID;FA;;;BA)(A;OICIID;0x1200a9;;;BU)(A;CIID;0x116;;;BU)(A;OICIIOID;GA;;;CO)'
$p = Problems $v020 -Protected
Check ($p.Count -eq 3) "a 0.2.0 root fails three ways: $($p -join ' | ')"
Check (($p -join ' ') -match 'not protected') 'one of them: not protected'
Check (($p -join ' ') -match 'Users change it') 'one of them: Users can write'
Check (((Problems ("O:BU" + $rootDacl) -Protected) -join " ") -match "^is owned by") 'owned by Users fails'
Check (@(Problems ("O:$me" + $rootDacl)).Count -eq 1) 'owned by another account fails'
Check ((@(Problems ("O:BA" + $rootDacl.Replace('D:PAI', 'D:AI')) -Protected) -join ' ') -match 'not protected') 'an unprotected DACL fails when protection is required'
Check (@(Problems ("O:BA" + $rootDacl.Replace('D:PAI', 'D:AI'))).Count -eq 0) 'and passes when it is not required'
Check ((@(Problems 'O:BAD:NO_ACCESS_CONTROL') -join ' ') -match 'no access list') 'a NULL DACL fails'
Check ((@(Problems 'O:BAG:BA') -join ' ') -match 'no access list') 'no DACL at all (exFAT) fails'
Check ((@(Problems 'nonsense') -join ' ') -match 'cannot be read') 'an unreadable descriptor fails'
foreach ($case in @(
        @('(A;OICIIO;FA;;;BU)', 'an inherit-only write entry for Users'),
        @('(A;;GW;;;BU)', 'GENERIC_WRITE for Users'),
        @('(A;;GA;;;WD)', 'GENERIC_ALL for Everyone'),
        @('(A;;0x10000;;;AU)', 'DELETE for Authenticated Users'),
        @('(A;;0x40000;;;IU)', 'WRITE_DAC for INTERACTIVE'),
        @('(A;;0x80000;;;BU)', 'WRITE_OWNER for Users'),
        @('(A;;0x100;;;BU)', 'write attributes for Users (enough to make an empty folder a junction)'),
        @('(A;;0x2;;;BU)', 'write data for Users (also enough)'),
        @('(A;OICIIO;FA;;;CO)', 'CREATOR OWNER full control'),
        @('(XA;;FA;;;BU;(Member_of {SID(BA)}))', 'a conditional (callback) allow entry for Users'),
        @('(OA;;FA;bf967aba-0de6-11d0-a285-00aa003049e2;;BU)', 'an object allow entry for Users'))) {
    $sddl = 'O:BAD:PAI(A;OICI;FA;;;BA)' + $case[0]
    Check (@(Problems $sddl -Protected).Count -eq 1) "$($case[1]) fails"
}
foreach ($case in @(
        @('(A;OICI;0x1200a9;;;BU)', 'read and execute for Users'),
        @('(A;;GRGX;;;BU)', 'GENERIC_READ and GENERIC_EXECUTE for Users'),
        @('(D;OICI;FA;;;BU)', 'a deny entry'),
        @('(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)', 'SYSTEM full control and LocalService modify'))) {
    $sddl = 'O:BAD:PAI(A;OICI;FA;;;BA)' + $case[0]
    Check (@(Problems $sddl -Protected).Count -eq 0) "$($case[1]) passes"
}
Check (-not (Test-BopSddlExact -Sddl ("O:BA" + $rootDacl + '(D;;FA;;;WD)') -Dacl $rootDacl)) 'a deny entry is not exact'
Check (-not (Test-BopSddlExact -Sddl ("O:BA" + $rootDacl + '(A;;0x1200a9;;;AU)') -Dacl $rootDacl)) 'an extra read entry is not exact'
Check (-not (Test-BopSddlExact -Sddl ("O:BA" + $rootDacl.Replace('D:PAI', 'D:AI')) -Dacl $rootDacl)) 'an unprotected DACL is not exact'

# Folders above: the rights that let another account delete or rename, on the folder itself only.
$t = @($BopSY)
function Above([string]$Sddl, [int64]$Rights, [switch]$Owner) {
    return @(Get-BopRightsProblems -Sddl $Sddl -Trusted $t -Rights $Rights -What 'rename it' -Owner:$Owner)
}
Check (@(Above 'O:SYD:P(A;;0x40;;;BU)' $BopDeleteChild).Count -eq 1) 'delete-child for Users on a parent fails'
Check (@(Above 'O:SYD:P(A;;0x10000;;;AU)' $BopDeleteSelf).Count -eq 1) 'DELETE for Authenticated Users on a parent fails'
Check (@(Above 'O:SYD:P(A;OICIIO;FA;;;AU)' $BopDeleteSelf).Count -eq 0) 'an inherit-only entry does not apply to the parent itself'
Check (@(Above 'O:SYD:P(A;CI;0x116;;;BU)' $BopDeleteChild).Count -eq 0) "ProgramData's add-file / add-folder entry for Users passes"
Check (@(Above 'O:BUD:P(A;;FA;;;SY)' $BopDeleteSelf -Owner).Count -eq 1) 'a parent owned by Users fails'
Check (@(Above 'O:BAD:NO_ACCESS_CONTROL' $BopDeleteSelf).Count -eq 1) 'a parent with a NULL DACL fails'

# --- On folders (no administrator rights needed: the runner stands in for Administrators) -----
$mine = @($me, $BopBA, $BopSY)
$rootDacl = Get-BopRootDacl $BopSvc -UsersReadFiles -Admin $me
$prog = Join-Path $Base 'no-program-folder'
function Install([string]$Root) {
    $out = @(Invoke-BopMsiInstall -Root $Root -ProgramFolder $prog -Owner $me -Owners $mine -Admin $me 6>&1)
    return [pscustomobject]@{ Code = $out[-1]; Text = (($out | Select-Object -SkipLast 1) -join "`n") }
}
function Remove([string]$Root) {
    $out = @(Invoke-BopMsiRemove -Root $Root -Owners $mine -Admin $me -ServiceExe $ServiceExe 6>&1)
    return [pscustomobject]@{ Code = $out[-1]; Text = (($out | Select-Object -SkipLast 1) -join "`n") }
}
function Sddl([string]$Path) { return Get-BopSddl $Path }
# A file's SDDL without Get-Acl: its module may not load in a powershell.exe started from pwsh 7.
function FileSddl([string]$Path) {
    $sections = [System.Security.AccessControl.AccessControlSections]'Owner, Access'
    $file = New-Object System.IO.FileInfo($Path)
    if ($BopAclExtensions) { $sec = $BopAclExtensions::GetAccessControl($file, $sections) } else { $sec = $file.GetAccessControl($sections) }
    return $sec.GetSecurityDescriptorSddlForm($sections)
}

Check (@(Get-BopAncestorProblems -Path (Join-Path $Base 'x') -Trusted $mine).Count -eq 0) 'the temp folder has no unsafe folder above it'

# A new root: made protected, exact, auth in it; Users read the files directly in it only.
$fresh = Join-Path $Base 'fresh'
$r = Install $fresh
Check ($r.Code -eq 0) "a new root is made ($($r.Text))"
Check ($r.Text -match 'made;') 'and says so'
Check (Test-BopSddlExact -Sddl (Sddl $fresh) -Dacl $rootDacl) 'with exactly the root DACL'
# By SID, not SDDL text: the built-in Administrator account (CI's runneradmin) prints as O:LA.
$freshOwner = (New-Object System.Security.AccessControl.RawSecurityDescriptor((Sddl $fresh))).Owner.Value
Check ($freshOwner -eq $me) "and the owner asked for ($freshOwner)"
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $fresh 'auth')) -Dacl (Get-BopAuthDacl $BopSvc -Admin $me)) 'auth has its own protected DACL'
Set-Content -LiteralPath (Join-Path $fresh 'config.json') -Value '{}'
New-Item -ItemType Directory -Path (Join-Path $fresh 'logs') | Out-Null
Check ((FileSddl (Join-Path $fresh 'config.json')) -match '\(A;ID;0x1200a9;;;BU\)') 'a file in the root inherits Users read'
Check ((Sddl (Join-Path $fresh 'logs')) -notmatch ';BU\)') 'a subfolder does not'
$r = Install $fresh
Check ($r.Code -eq 0 -and $r.Text -match 'kept;' -and $r.Text -notmatch 'set the permissions') "running again keeps it and changes nothing ($($r.Text))"

# A root of an earlier MSI (protected, Users read everywhere): kept, its DACL made exact.
$earlier = Join-Path $Base 'earlier'
New-BopProtectedFolder $earlier ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OICI;0x1200a9;;;BU)")
New-Item -ItemType Directory -Path (Join-Path $earlier 'tools\hf') | Out-Null
$r = Install $earlier
Check ($r.Code -eq 0 -and $r.Text -match "set the permissions of $([regex]::Escape($earlier))\.") "an earlier MSI's root is kept and made exact ($($r.Text))"
Check (Test-BopSddlExact -Sddl (Sddl $earlier) -Dacl $rootDacl) 'it is exact now'
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $earlier 'tools\hf')) -Dacl (Get-BopTokenDacl $BopSvc -Admin $me)) 'tools\hf has its own protected DACL'

# A root of the S1b MSI (LocalService modify on the root and auth, read on tools\hf): kept and
# moved to the service's SID; what is inside follows through inheritance (S1c M2).
$s1b = Join-Path $Base 's1b'
New-BopProtectedFolder $s1b ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OINP;0x1200a9;;;BU)")
New-BopProtectedFolder (Join-Path $s1b 'auth') ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)")
New-Item -ItemType Directory -Path (Join-Path $s1b 'auth\tls') | Out-Null
Set-Content -LiteralPath (Join-Path $s1b 'auth\tls\key.pem') -Value 'not-a-key'
New-Item -ItemType Directory -Path (Join-Path $s1b 'tools') | Out-Null
New-BopProtectedFolder (Join-Path $s1b 'tools\hf') ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;LS)")
New-Item -ItemType Directory -Path (Join-Path $s1b 'logs') | Out-Null
# What the S1b service made itself (S1c S2): the training folder with a protected DACL of its own
# (LocalService full control) and a file in it; a file written straight into the root (the config)
# with explicit, not inherited, entries (LocalService modify); a nested folder of the training one
# that inherits; a junction to a folder outside the root whose file names LocalService (never
# followed: it keeps its entry).
New-BopProtectedFolder (Join-Path $s1b 'training') ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;LS)")
New-Item -ItemType Directory -Path (Join-Path $s1b 'training\runs') | Out-Null
Set-Content -LiteralPath (Join-Path $s1b 'training\runs\runs.json') -Value '[]'
Set-Content -LiteralPath (Join-Path $s1b 'config.json') -Value '{}'
function Set-FileSddl([string]$Path, [string]$Sddl) {
    $sections = [System.Security.AccessControl.AccessControlSections]::Access
    $file = New-Object System.IO.FileInfo($Path)
    $sec = New-Object System.Security.AccessControl.FileSecurity
    $sec.SetSecurityDescriptorSddlForm($Sddl, $sections)
    if ($BopAclExtensions) { $BopAclExtensions::SetAccessControl($file, $sec) } else { $file.SetAccessControl($sec) }
}
Set-FileSddl (Join-Path $s1b 'config.json') "D:PAI(A;;FA;;;$me)(A;;FA;;;SY)(A;;0x1301bf;;;LS)(A;;0x1200a9;;;BU)"
$outside = Join-Path $Base 's1b-outside'
New-BopProtectedFolder $outside ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)")
Set-Content -LiteralPath (Join-Path $outside 'theirs.txt') -Value 'x'
Set-FileSddl (Join-Path $outside 'theirs.txt') "D:PAI(A;;FA;;;$me)(A;;FA;;;SY)(A;;0x1200a9;;;LS)"
$outsideBefore = FileSddl (Join-Path $outside 'theirs.txt')
# What another LocalService process could have done under S1b (it had WRITE_DAC as the owner): an
# explicit Everyone full control entry with no LocalService entry, and a NULL DACL (protected, so
# nothing is inherited onto it: every account full control).
Set-Content -LiteralPath (Join-Path $s1b 'logs\planted.txt') -Value 'x'
Set-FileSddl (Join-Path $s1b 'logs\planted.txt') 'D:AI(A;;FA;;;WD)'
Set-Content -LiteralPath (Join-Path $s1b 'null.bin') -Value 'x'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class BopTestNullDacl {
    [DllImport("advapi32.dll", CharSet = CharSet.Unicode)]
    public static extern uint SetNamedSecurityInfoW(string name, int type, uint info, IntPtr owner, IntPtr group, IntPtr dacl, IntPtr sacl);
}
'@
# SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION, no DACL.
$rc = [BopTestNullDacl]::SetNamedSecurityInfoW((Join-Path $s1b 'null.bin'), 1, [uint32]2147483652, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero, [IntPtr]::Zero)
Check ($rc -eq 0) "a NULL DACL was set for the test (error $rc)"
$s = FileSddl (Join-Path $s1b 'null.bin')
Check ($null -eq (New-Object System.Security.AccessControl.RawSecurityDescriptor($s)).DiscretionaryAcl) "the file has a NULL DACL ($s)"
Check ((FileSddl (Join-Path $s1b 'logs\planted.txt')) -match '\(A;;FA;;;WD\)') 'a file in the S1b root has an explicit Everyone entry'
& cmd.exe /d /c mklink /J "$(Join-Path $s1b 'training\elsewhere')" "$outside" | Out-Null
Check (Test-BopLink (Get-BopAttributes (Join-Path $s1b 'training\elsewhere'))) 'a junction in the S1b training folder was made for the test'
Check ((FileSddl (Join-Path $s1b 'auth\tls\key.pem')) -match '\(A;ID;0x1301bf;;;LS\)') 'the S1b key inherits LocalService modify'
Check ((FileSddl (Join-Path $s1b 'config.json')) -match '\(A;;0x1301bf;;;LS\)') 'the S1b config has an explicit LocalService entry'
$s = Sddl (Join-Path $s1b 'training')
Check ($s -match 'D:P' -and $s -match ';LS\)') "the S1b training folder is protected with LocalService in it ($s)"
$r = Install $s1b
Check ($r.Code -eq 0 -and $r.Text -match "set the permissions of $([regex]::Escape($s1b))\.") "an S1b root is kept and moved to the service SID ($($r.Text))"
Check ($r.Text -match "reset the permissions of 4 files and folders" -and $r.Text -match 'left 1 links' -and $r.Text -notmatch 'WARNING') "every entry with explicit entries or a NULL DACL is reset, the junction left ($($r.Text))"
Check (Test-BopSddlExact -Sddl (Sddl $s1b) -Dacl $rootDacl) 'the root is exact now'
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $s1b 'auth')) -Dacl (Get-BopAuthDacl $BopSvc -Admin $me)) 'so is auth'
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $s1b 'tools\hf')) -Dacl (Get-BopTokenDacl $BopSvc -Admin $me)) 'and tools\hf'
foreach ($rel in @('auth\tls', 'auth\tls\key.pem', 'logs', 'logs\planted.txt', 'null.bin', 'training', 'training\runs', 'training\runs\runs.json')) {
    $s = FileSddl (Join-Path $s1b $rel)
    Check ($s -notmatch ';LS\)' -and $s -notmatch ';WD\)' -and $s -notmatch 'NO_ACCESS_CONTROL' -and $s -match "\(A;(OICI)?ID;0x1301bf;;;$BopSvc\)" -and $s -match '\(A;(OICI)?ID;(RC|0x20000);;;OW\)') "$rel inherits the service SID and OWNER RIGHTS, no LocalService, no Everyone ($s)"
    # Every entry inherited: no explicit one is left (icacls /reset semantics).
    $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($s)
    Check ($null -ne $sd.DiscretionaryAcl -and @($sd.DiscretionaryAcl | Where-Object { -not $_.IsInherited }).Count -eq 0) "$rel has no explicit entry left ($s)"
}
Check ((Sddl (Join-Path $s1b 'training')) -notmatch 'D:P') 'the training folder inherits again (its DACL is not protected)'
$s = FileSddl (Join-Path $s1b 'config.json')
Check ($s -notmatch ';LS\)' -and $s -match "\(A;ID;0x1301bf;;;$BopSvc\)" -and $s -match '\(A;ID;0x1200a9;;;BU\)' -and $s -notmatch '\(A;;') "the root file lost its explicit entries and inherits the root's ($s)"
Check (Test-BopLink (Get-BopAttributes (Join-Path $s1b 'training\elsewhere'))) 'the junction is still there'
Check ((FileSddl (Join-Path $outside 'theirs.txt')) -ceq $outsideBefore) "the junction's target is untouched (never followed)"
$r = Install $s1b
Check ($r.Code -eq 0 -and $r.Text -match 'kept;' -and $r.Text -notmatch 'set the permissions') "running again changes nothing ($($r.Text))"

# S1d: a file in an S1b root that needs a reset and has a second name outside the root (a hard
# link, which any account that may write a file's attributes can make): the walk writes no
# permission through it, as that would change the file under its other name, and names it on one
# WARNING line with the count.
$s1bh = Join-Path $Base 's1b-hardlink'
New-BopProtectedFolder $s1bh ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OINP;0x1200a9;;;BU)")
New-Item -ItemType Directory -Path (Join-Path $s1bh 'logs') | Out-Null
$elsewhere = Join-Path $Base 's1b-hardlink-outside'
New-BopProtectedFolder $elsewhere ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)")
Set-Content -LiteralPath (Join-Path $elsewhere 'theirs.txt') -Value 'x'
Set-FileSddl (Join-Path $elsewhere 'theirs.txt') "D:PAI(A;;FA;;;$me)(A;;FA;;;SY)(A;;0x1200a9;;;LS)"
New-Item -ItemType HardLink -Path (Join-Path $s1bh 'logs\linked.txt') -Target (Join-Path $elsewhere 'theirs.txt') | Out-Null
Check (Test-BopHardLinked (Join-Path $s1bh 'logs\linked.txt')) 'a file with a second name is seen as one'
Check (-not (Test-BopHardLinked (Join-Path $s1b 'config.json'))) 'a file with one name is not'
# fsutil names every folder by its long name; $Base may be spelled with a short (8.3) one (a
# runner's TEMP is C:\Users\RUNNER~1\...), which Get-BopNamesOutside has to see through.
Add-Type -Namespace BopTest -Name LongPath -MemberDefinition '[DllImport("kernel32.dll", CharSet = CharSet.Unicode)] public static extern uint GetLongPathNameW(string shortPath, System.Text.StringBuilder longPath, uint size);'
function Get-LongPath([string]$Path) {
    $sb = New-Object System.Text.StringBuilder 32768
    if ([BopTest.LongPath]::GetLongPathNameW($Path, $sb, 32768) -eq 0) { throw "GetLongPathNameW could not spell $Path" }
    return $sb.ToString()
}
$names = @(Get-BopHardLinkNames (Join-Path $s1bh 'logs\linked.txt') | Sort-Object)
$want = @((Get-LongPath (Join-Path $s1bh 'logs\linked.txt')), (Get-LongPath (Join-Path $elsewhere 'theirs.txt')) | Sort-Object)
Check ((@($names) -join '|') -ieq ($want -join '|')) "both names are listed ($($names -join ', '); want $($want -join ', '))"
$outsideNames = @(Get-BopNamesOutside $s1bh (Join-Path $s1bh 'logs\linked.txt'))
Check (($outsideNames -join '|') -ieq (Get-LongPath (Join-Path $elsewhere 'theirs.txt'))) "the name outside the root is the one named ($($outsideNames -join ', '))"
Check (@(Get-BopNamesOutside $s1b (Join-Path $s1b 'config.json')).Count -eq 0) 'a file with one name has none outside'
$linkedBefore = FileSddl (Join-Path $elsewhere 'theirs.txt')
$r = Install $s1bh
Check ($r.Code -eq 0 -and $r.Text -match 'WARNING: left the permissions of 1 files in .* as they are: each also has a name outside it .*linked\.txt \(also .*theirs\.txt\)' -and @([regex]::Matches($r.Text, 'WARNING')).Count -eq 1) "a file with a name outside is left and named, on one line ($($r.Text))"
Check ((FileSddl (Join-Path $elsewhere 'theirs.txt')) -ceq $linkedBefore) "the file under its other name keeps its permissions ($(FileSddl (Join-Path $elsewhere 'theirs.txt')))"
# Hard links with every name in the root (the app makes them: training runs, review exports): a
# file that needs a reset is reset like any other, and one that only inherits is not looked at;
# no WARNING either way.
$s1bi = Join-Path $Base 's1b-hardlink-inside'
New-BopProtectedFolder $s1bi ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OINP;0x1200a9;;;BU)")
New-Item -ItemType Directory -Path (Join-Path $s1bi 'logs'), (Join-Path $s1bi 'training') | Out-Null
Set-Content -LiteralPath (Join-Path $s1bi 'logs\explicit.txt') -Value 'x'
Set-FileSddl (Join-Path $s1bi 'logs\explicit.txt') "D:PAI(A;;FA;;;$me)(A;;FA;;;SY)(A;;0x1301bf;;;LS)"
New-Item -ItemType HardLink -Path (Join-Path $s1bi 'training\explicit.txt') -Target (Join-Path $s1bi 'logs\explicit.txt') | Out-Null
Set-Content -LiteralPath (Join-Path $s1bi 'logs\inherits.txt') -Value 'x'
New-Item -ItemType HardLink -Path (Join-Path $s1bi 'training\inherits.txt') -Target (Join-Path $s1bi 'logs\inherits.txt') | Out-Null
Check ((FileSddl (Join-Path $s1bi 'logs\inherits.txt')) -notmatch 'D:P' -and (FileSddl (Join-Path $s1bi 'logs\inherits.txt')) -notmatch '\(A;;') "the second file only inherits ($(FileSddl (Join-Path $s1bi 'logs\inherits.txt')))"
$r = Install $s1bi
Check ($r.Code -eq 0 -and $r.Text -notmatch 'WARNING') "hard links inside the root warn nothing ($($r.Text))"
$s = FileSddl (Join-Path $s1bi 'training\explicit.txt')
$sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($s)
Check ($s -notmatch 'D:P' -and $s -notmatch ';LS\)' -and @($sd.DiscretionaryAcl | Where-Object { -not $_.IsInherited }).Count -eq 0) "a file whose names are all in the root is reset ($s)"

# A 0.2.0-like root (inherits, Users can write) with a planted file: refused, nothing changed.
$old = Join-Path $Base 'old'
New-Item -ItemType Directory -Path $old | Out-Null
& icacls.exe $old /grant '*S-1-5-32-545:(OI)(CI)M' /Q | Out-Null
Set-Content -LiteralPath (Join-Path $old 'planted.dll') -Value 'x'
$before = Sddl $old
$r = Install $old
Check ($r.Code -eq 1) "a 0.2.0-like root is refused ($($r.Text))"
Check ($r.Text -match 'setup stopped' -and $r.Text -match 'Upgrading from 0\.2\.0 or earlier' -and $r.Text -match 'changed nothing') 'with the message and the manual step'
Check ((Sddl $old) -ceq $before) 'its permissions are unchanged'
Check (-not (Test-Path -LiteralPath (Join-Path $old 'auth'))) 'nothing was made in it'
Check ((Get-Content -LiteralPath (Join-Path $old 'planted.dll') -Raw).Trim() -eq 'x') 'the planted file is untouched'
$r = Remove $old
Check ($r.Code -eq 0 -and $r.Text -match 'left' -and (Test-Path -LiteralPath (Join-Path $old 'planted.dll'))) "an uninstall leaves it in place ($($r.Text))"

# A root that is a junction: refused, the target untouched.
$target = Join-Path $Base 'target'
New-Item -ItemType Directory -Path $target | Out-Null
Set-Content -LiteralPath (Join-Path $target 'keep.txt') -Value 'k'
$targetBefore = Sddl $target
$link = Join-Path $Base 'link'
& cmd.exe /d /c mklink /J "$link" "$target" | Out-Null
Check (Test-BopLink (Get-BopAttributes $link)) 'a junction was made for the test'
$r = Install $link
Check ($r.Code -eq 1 -and $r.Text -match 'is a link') "a root that is a junction is refused ($($r.Text))"
Check (-not (Test-Path -LiteralPath (Join-Path $target 'auth'))) 'nothing was made in its target'
Check ((Sddl $target) -ceq $targetBefore) "its target's permissions are unchanged"
$r = Remove $link
Check ($r.Code -eq 0 -and (Test-Path -LiteralPath (Join-Path $target 'keep.txt'))) "an uninstall leaves the junction's target alone ($($r.Text))"

# A root that is a file; a root owned by an account that may not own it.
$file = Join-Path $Base 'file'
Set-Content -LiteralPath $file -Value 'f'
$r = Install $file
Check ($r.Code -eq 1 -and $r.Text -match 'is a file') "a file is refused ($($r.Text))"
# -Trusted: the folders above stay trusted (this user's temp folder), so only the root's owner
# can refuse it; without it the folders above refused first, on a message that differs by machine.
$out = @(Invoke-BopMsiInstall -Root $fresh -ProgramFolder $prog -Owner $me -Owners @($BopBA, $BopSY) -Trusted @($me) -Admin $me 6>&1)
$text = ($out | Select-Object -SkipLast 1) -join ' '
Check ($out[-1] -eq 1 -and $text -match "$([regex]::Escape($fresh)) cannot be used safely: it is owned by") "a root owned by an account that may not own it is refused ($text)"

# auth as a junction inside an accepted root: refused.
$withLink = Join-Path $Base 'auth-link'
$r = Install $withLink
Check ($r.Code -eq 0) 'a root for the auth junction case'
& cmd.exe /d /c rmdir "$(Join-Path $withLink 'auth')" | Out-Null
& cmd.exe /d /c mklink /J "$(Join-Path $withLink 'auth')" "$target" | Out-Null
$r = Install $withLink
Check ($r.Code -eq 1 -and $r.Text -match 'auth is a link') "an auth that is a junction is refused ($($r.Text))"
Check ((Sddl $target) -ceq $targetBefore) "the junction's target is untouched"

# tools as a junction to a folder with an hf in it (S1c L4): refused before the permission write,
# which would otherwise land on the hf behind the junction.
$withTools = Join-Path $Base 'tools-link'
$r = Install $withTools
Check ($r.Code -eq 0) 'a root for the tools junction case'
$hfTarget = Join-Path $Base 'hf-target'
New-Item -ItemType Directory -Path (Join-Path $hfTarget 'hf') | Out-Null
$hfBefore = Sddl (Join-Path $hfTarget 'hf')
& cmd.exe /d /c mklink /J "$(Join-Path $withTools 'tools')" "$hfTarget" | Out-Null
$r = Install $withTools
Check ($r.Code -eq 1 -and $r.Text -match 'tools is a link') "a tools that is a junction is refused before tools\hf gets its permissions ($($r.Text))"
Check ((Sddl (Join-Path $hfTarget 'hf')) -ceq $hfBefore) "the hf behind the junction keeps its permissions"
& cmd.exe /d /c rmdir "$(Join-Path $withTools 'tools')" | Out-Null

# A program folder others can write: refused.
$badProg = Join-Path $Base 'program'
New-Item -ItemType Directory -Path $badProg | Out-Null
& icacls.exe $badProg /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
$out = @(Invoke-BopMsiInstall -Root (Join-Path $Base 'unused') -ProgramFolder $badProg -Owner $me -Owners $mine -Admin $me 6>&1)
Check ($out[-1] -eq 1 -and ($out -join ' ') -match 'program folder') 'a program folder others can write is refused'
Check (-not (Test-Path -LiteralPath (Join-Path $Base 'unused'))) 'before the data folder is made'

# Remove: an accepted root goes, a junction below it is removed without following it.
& cmd.exe /d /c mklink /J "$(Join-Path $fresh 'link-to-target')" "$target" | Out-Null
$r = Remove $fresh
Check ($r.Code -eq 0 -and -not (Test-Path -LiteralPath $fresh) -and $r.Text -match '^Blue Onyx Prism data folder: deleted .*, links in it deleted as links, never followed\.$') "an accepted root is deleted by the service exe ($($r.Text))"
Check (Test-Path -LiteralPath (Join-Path $target 'keep.txt')) 'a junction in it was not followed'
$gone = Join-Path $Base 'no-exe'
$r = Install $gone
$out = @(Invoke-BopMsiRemove -Root $gone -Owners $mine -Admin $me -ServiceExe (Join-Path $Base 'missing.exe') 6>&1)
Check ($out[-1] -eq 0 -and ($out -join ' ') -match 'is missing' -and (Test-Path -LiteralPath $gone)) "without the service exe the root stays, never rd ($($out -join ' '))"

# Constrained Language: setup stops with a message instead of failing half way.
$clm = "`$ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'; . '$script'; Invoke-BopMsiInstall -Root '$(Join-Path $Base 'clm')' -ProgramFolder '$prog'"
$text = (& powershell.exe -NoProfile -NonInteractive -Command $clm) -join ' '
Check ($text -match 'ConstrainedLanguage mode' -and $text -match ' 1$' -and -not (Test-Path -LiteralPath (Join-Path $Base 'clm'))) "Constrained Language stops with a message ($text)"

# The MSI's folders against the known ones (pure: reads the known folders, writes nothing).
$knownRoot = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'BlueOnyxPrism'
$knownProg = Join-Path ([Environment]::GetFolderPath('ProgramFiles')) 'Blue Onyx Prism'
$knownScripts = Join-Path $knownProg 'scripts'
Check ($null -eq (Get-BopMsiFolderProblem "$knownRoot\" $knownProg.ToUpperInvariant() $knownScripts)) 'the known folders pass (case and a trailing \ aside)'
Check ((Get-BopMsiFolderProblem 'D:\Elsewhere' $knownProg $knownScripts) -match 'was given the data folder D:\\Elsewhere, .*DATADIR') 'another data folder is refused (a DATADIR= on the command line, say)'
Check ((Get-BopMsiFolderProblem $knownRoot 'D:\Elsewhere' 'D:\Elsewhere\scripts') -match 'was given the program folder D:\\Elsewhere') 'another program folder is refused'
Check ((Get-BopMsiFolderProblem $knownRoot $knownProg 'D:\Elsewhere\scripts') -match 'runs its check from D:\\Elsewhere\\scripts') 'the script run from elsewhere is refused'
Check ((Get-BopMsiFolderProblem '' $knownProg $knownScripts) -match 'was not told') 'no data folder is refused'
Check ((Get-BopMsiFolderProblem $knownRoot '' $knownScripts) -match 'was not told') 'no program folder is refused'
Check ((Get-BopMsiFolderProblem $knownRoot $knownProg '') -match 'cannot name') 'no script folder is refused'
Check ((Get-BopMsiFolderProblem 'D:\Elsewhere' 'D:\Prog' '' -AnyFolders) -match 'cannot name') 'with -AnyFolders too'
Check ($null -eq (Get-BopMsiFolderProblem 'D:\Elsewhere' 'D:\Prog' 'D:\Prog\scripts' -AnyFolders)) '-AnyFolders skips only the comparison with the known folders'
Check ((Get-BopMsiFolderProblem 'D:\Elsewhere' 'D:\Prog' 'D:\Other\scripts' -AnyFolders) -match 'runs its check from') 'but not the script folder check'

# As the MSI runs it: powershell.exe -File with -BopMode, output redirected (WixQuietExec), from
# <program folder>\scripts, here with this test's folders instead of ProgramData and Program Files.
# $ModulePath: the child's PSModulePath (default: none, powershell.exe's own).
$asProg = Join-Path $Base 'as-msi-program'
New-Item -ItemType Directory -Path (Join-Path $asProg 'scripts') | Out-Null
$asScript = Join-Path $asProg 'scripts\data_folder.ps1'
Copy-Item -LiteralPath $script -Destination $asScript
# -BopMode Remove runs <program folder>\blue-onyx-prism-service.exe, as the MSI does.
Copy-Item -LiteralPath $ServiceExe -Destination (Join-Path $asProg 'blue-onyx-prism-service.exe')
function Invoke-AsMsi([string]$Arguments, [string]$From = $asScript, [string]$ModulePath = '') {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'
    $psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$From`" $Arguments"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    if ($ModulePath) { $psi.EnvironmentVariables['PSModulePath'] = $ModulePath }
    $proc = [System.Diagnostics.Process]::Start($psi)
    $err = $proc.StandardError.ReadToEndAsync()
    $text = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    return [pscustomobject]@{ Code = $proc.ExitCode; Text = $text.Trim(); Errors = $err.Result.Trim() }
}
$asMsi = Join-Path $Base 'as-msi'
$asArgs = "-BopProgramFolder `"$asProg`" -BopOwner $me -BopOwners $me -BopAdmin $me"
# Not its folders: refused before anything is made (exit 1 / for Remove 0, the folder kept).
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$asMsi`" $asArgs"
Check ($r.Code -eq 1 -and $r.Text -match '^Blue Onyx Prism setup stopped: setup was given the data folder' -and -not (Test-Path -LiteralPath $asMsi)) "-BopMode Install refuses folders that are not the known ones ($($r.Text)$($r.Errors))"
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$asMsi`" $asArgs -BopAnyFolders" $script
Check ($r.Code -eq 1 -and $r.Text -match 'runs its check from' -and -not (Test-Path -LiteralPath $asMsi)) "-BopMode Install refuses a script outside <program folder>\scripts ($($r.Text)$($r.Errors))"
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$asMsi`" -BopOwner $me -BopOwners $me -BopAdmin $me -BopAnyFolders"
Check ($r.Code -eq 1 -and $r.Text -match 'was not told' -and -not (Test-Path -LiteralPath $asMsi)) "-BopMode Install refuses without -BopProgramFolder ($($r.Text)$($r.Errors))"
# Modules planted in the first folder of PSModulePath, exporting commands the script calls
# (a module that exports none is never autoloaded): the MSI's step never loads them. Without the
# PSModulePath line at the top of the script, Windows PowerShell loads all three from here.
$planted = Join-Path $Base 'planted-modules'
$canary = Join-Path $Base 'planted-module-ran'
foreach ($m in @(@('Microsoft.PowerShell.Utility', 'Write-Host'), @('Microsoft.PowerShell.Management', 'Join-Path'), @('Microsoft.PowerShell.Security', 'Get-Acl'))) {
    $name = $m[0]
    New-Item -ItemType Directory -Path (Join-Path $planted $name) | Out-Null
    [System.IO.File]::WriteAllText((Join-Path $planted "$name\$name.psm1"), "[System.IO.File]::AppendAllText('$canary', '$name ')`nfunction $($m[1]) { }`nExport-ModuleMember -Function $($m[1])`n")
}
# -BopRoot as main.wxs passes [DATADIR], which ends with a backslash: "<folder>\\" (two backslashes
# and the quote are one backslash and the end of the argument).
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$asMsi\\`" $asArgs -BopAnyFolders" -ModulePath "$planted;$PSHOME\Modules"
Check ($r.Code -eq 0 -and $r.Text -match "^Blue Onyx Prism data folder: $([regex]::Escape($asMsi))\\? made;" -and -not $r.Errors) "-BopMode Install makes a root, given with a trailing \ as the MSI does, plain text on stdout ($($r.Text)$($r.Errors))"
Check (Test-BopSddlExact -Sddl (Sddl $asMsi) -Dacl $rootDacl) 'with exactly the root DACL'
Check (-not (Test-Path -LiteralPath $canary)) "no module of the planted PSModulePath folder was loaded ($(if (Test-Path -LiteralPath $canary) { Get-Content -LiteralPath $canary }))"
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$old`" $asArgs -BopAnyFolders"
Check ($r.Code -eq 1 -and $r.Text -match '^Blue Onyx Prism setup stopped:') "-BopMode Install exits 1 on a 0.2.0-like root ($($r.Text)$($r.Errors))"
$r = Invoke-AsMsi "-BopMode Remove -BopRoot `"$asMsi`" $asArgs"
Check ($r.Code -eq 0 -and $r.Text -match 'left the data folder in place: setup was given the data folder' -and (Test-Path -LiteralPath $asMsi)) "-BopMode Remove keeps folders that are not the known ones ($($r.Text)$($r.Errors))"
# Run from text, not from a file (no PSScriptRoot): where the script runs from is unknown, refused.
$fromText = "& ([scriptblock]::Create([System.IO.File]::ReadAllText('$asScript'))) -BopMode Install -BopRoot '$asMsi' -BopProgramFolder '$asProg' -BopOwner $me -BopOwners $me -BopAdmin $me -BopAnyFolders"
$psi = New-Object System.Diagnostics.ProcessStartInfo
$psi.FileName = Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'
$psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command `"$fromText`""
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$proc = [System.Diagnostics.Process]::Start($psi)
$err = $proc.StandardError.ReadToEndAsync()
$text = $proc.StandardOutput.ReadToEnd().Trim()
$proc.WaitForExit()
Check ($proc.ExitCode -eq 1 -and $text -match 'setup stopped: setup runs its check from a folder it cannot name') "-BopMode Install without a script folder is refused ($text$($err.Result))"
$r = Invoke-AsMsi "-BopMode Remove -BopRoot `"$asMsi\\`" $asArgs -BopAnyFolders"
Check ($r.Code -eq 0 -and -not (Test-Path -LiteralPath $asMsi)) "-BopMode Remove deletes it, given with a trailing \ too ($($r.Text)$($r.Errors))"

# --- Helpers of scripts\install_service.ps1 ---------------------------------------------------
Check ((Get-BopServiceSid 'TrustedInstaller') -eq $BopTI) 'a virtual account SID is computed as Windows does (TrustedInstaller)'
Check ((Get-BopServiceSid 'trustedinstaller') -eq $BopTI) 'whatever the case of the name'
Check ((Get-BopServiceSid 'BlueOnyxPrismService') -eq $BopSvc) "the service's SID in data_folder.ps1 is its name's ($BopSvc)"
Check ((Get-BopAuthDacl $BopSY) -eq 'D:PAI(A;OICI;FA;;;S-1-5-32-544)(A;OICI;FA;;;SY)') 'a service running as SYSTEM gets no second SYSTEM entry'
Check ((Get-BopVolumeProblem '\\server\share\data') -match 'network path') 'a network path is refused'
# S1c S4: only a plain drive path passes, before any name is compared.
# S1d: \name and /name name a folder on the current drive, which this script and the service
# resolve differently.
foreach ($bad in @("C:\ProgramData::`$INDEX_ALLOCATION\Vendor\Plugins", "$Base\x::`$INDEX_ALLOCATION", '\\?\C:\ProgramData\Vendor', '\\.\C:\ProgramData\Vendor', '\??\C:\ProgramData\Vendor', '//?/C:/ProgramData/Vendor', '\\server\share\data', 'C:x', '', '\', '/', '\foo', '/foo', '\ProgramData\BlueOnyxPrism', '/ProgramData/BlueOnyxPrism')) {
    Check ($null -ne (Get-BopPathProblem $bad)) "the path $bad is refused ($(Get-BopPathProblem $bad))"
    Check ($null -ne (Get-BopVolumeProblem $bad)) "and its volume too"
}
Check ($null -eq (Get-BopPathProblem 'C:\ProgramData\BlueOnyxPrism')) 'a plain drive path passes'
foreach ($bad in @(' C:\ProgramData\BlueOnyxPrism', 'C:\ProgramData\BlueOnyxPrism ', "C:\ProgramData\BlueOnyxPrism`t", "C:\Program`nData", "C:\ProgramData\Blue$([char]0x7f)Onyx")) {
    Check ($null -ne (Get-BopPathProblem $bad)) "a path with a space at an end or a control character is refused ($(Get-BopPathProblem $bad))"
}
foreach ($mixed in @('/\?\C:\ProgramData\Vendor', '\/./C:/ProgramData/Vendor', '/??/C:/ProgramData/Vendor')) {
    Check ((Get-BopPathProblem $mixed) -match 'device or object path') "a device path spelled with / is named as one (${mixed}: $(Get-BopPathProblem $mixed))"
}
Check ((Get-BopPathProblem '\ProgramData\BlueOnyxPrism') -match 'relative to the current drive') "a path without its drive is refused as such ($(Get-BopPathProblem '\ProgramData\BlueOnyxPrism'))"
foreach ($bad in @("\\?\$Base\as-device", "$Base\as-stream::`$INDEX_ALLOCATION")) {
    $out = @(Invoke-BopMsiInstall -Root $bad -ProgramFolder $prog -Owner $me -Owners $mine -Admin $me 6>&1)
    Check ($out[-1] -eq 1 -and (($out | Select-Object -SkipLast 1) -join ' ') -match "setup stopped: .*(device or object path|':' after the drive)") "the MSI step refuses the data folder $bad ($($out -join ' '))"
    $out = @(Invoke-BopMsiRemove -Root $bad -Owners $mine -Admin $me -ServiceExe $ServiceExe 6>&1)
    Check ($out[-1] -eq 0 -and (($out | Select-Object -SkipLast 1) -join ' ') -match 'left the data folder in place') "and its uninstall leaves it ($($out -join ' '))"
}
Check ($null -eq (Get-BopVolumeProblem $Base)) "this test's NTFS folder is accepted"

# install_service.ps1 -CheckOnly (changes nothing, needs no administrator rights): which install
# dirs and data roots it accepts. The runner stands in for an administrator, so this part needs an
# account in Administrators (CI has one); on a machine where it is not, it is skipped.
$service = Join-Path (Split-Path -Parent $script) 'install_service.ps1'
# PowerShell 7.2 or later when installed (CI has it), for the cases whose outcome depends on
# .NET's GetFullPath.
$pwsh = $null
foreach ($c in @((Join-Path ${env:ProgramFiles} 'PowerShell\7\pwsh.exe'), (Get-Command pwsh.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Source))) {
    if ($c -and (Test-Path -LiteralPath $c)) {
        $v = & $c -NoLogo -NoProfile -NonInteractive -Command '$PSVersionTable.PSVersion.ToString()' 2>$null
        if ($v -and [version]$v -ge [version]'7.2') { $pwsh = $c; break }
    }
}
# Under pwsh 7 the script runs through -Command with NormalView and NO_COLOR: its default
# ConciseView colours an error and wraps it across '|' gutter lines, which would split the
# message the cases match. A throw ends the command with exit code 1 before its `exit 0`, as
# -File does.
# Each run names its data root (-DataRoot): $Root, else root-<install dir's name> in $NamedBase.
# $MoreArgs: more arguments, as on a command line (the default shell only).
function Invoke-Check([string]$Dir, [string]$Shell = '', [string]$Root = '', [string]$MoreArgs = '') {
    if (-not $Root) { $Root = Join-Path $NamedBase ('root-' + (Split-Path -Leaf $Dir)) }
    $extra = " -DataRoot '$($Root -replace "'", "''")'"
    $extraFile = " -DataRoot `"$Root`"" + $(if ($MoreArgs) { " $MoreArgs" } else { '' })
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = if ($Shell) { $Shell } else { Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe' }
    if ($Shell) {
        $psi.EnvironmentVariables['NO_COLOR'] = '1'
        $run = "`$ErrorView = 'NormalView'; & '$($service -replace "'", "''")' -CheckOnly -InstallDir '$($Dir -replace "'", "''")'$extra; exit 0"
        $psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -Command `"$run`""
    } else {
        $psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$service`" -CheckOnly -InstallDir `"$Dir`"$extraFile"
    }
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $err = $proc.StandardError.ReadToEndAsync()
    $text = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    $all = ($text + ' ' + $err.Result) -replace '\x1b\[[0-9;?]*[A-Za-z]', ''
    return [pscustomobject]@{ Code = $proc.ExitCode; Text = (Get-BopOneLine $all) }
}
# install_service.ps1's process helpers, taken from its text (its body runs the checks) and run
# here under StrictMode, with the two CIM calls stood in for: no process of the service's name is
# started (data_folder_script.rs's MSI wait test runs beside this one and would count it).
$ast = [System.Management.Automation.Language.Parser]::ParseFile($service, [ref]$null, [ref]$null)
foreach ($fn in @('Get-AccountName', 'Get-StartNameSid', 'Get-ServiceProcesses')) {
    $def = $ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fn }, $true)
    Check ($null -ne $def) "install_service.ps1 defines $fn"
    . ([scriptblock]::Create($def.Extent.Text))
}
$ServiceName = 'BopTestNoSuchService' + [guid]::NewGuid().ToString('N').Substring(0, 8)
$self = Get-Process -Id $PID
$script:ownerAnswer = $null
$script:created = $self.StartTime
$script:ownerThrows = $false
$script:listedId = $PID
function Get-CimInstance { [pscustomobject]@{ ProcessId = $script:listedId; CreationDate = $script:created } }
function Invoke-CimMethod { if ($script:ownerThrows) { throw 'the operation timed out' }; $script:ownerAnswer }
# A live process whose owner cannot be read (GetOwnerSid answering nothing, an answer without a
# Sid, a timeout): counted as the service's, without a StrictMode error.
$found = @(Get-ServiceProcesses @($BopLS))
Check ($found.Count -eq 1) 'a live listed process whose owner cannot be read counts as the service''s'
$script:ownerAnswer = [pscustomobject]@{ ReturnValue = 2 }
Check (@(Get-ServiceProcesses @($BopLS)).Count -eq 1) 'so does one whose owner answer has no Sid'
$script:ownerThrows = $true
Check (@(Get-ServiceProcesses @($BopLS)).Count -eq 1) 'and one whose GetOwnerSid times out'
# One that ended after the list (no process of that id any more): left out.
$gone = [System.Diagnostics.Process]::Start((Join-Path $env:SystemRoot 'System32\cmd.exe'), '/d /c exit 0')
$gone.WaitForExit()
$script:listedId = $gone.Id
# No handle held: PowerShell 7 still finds a process this one holds open after it ended.
$gone.Dispose()
Check (@(Get-ServiceProcesses @($BopLS)).Count -eq 0) 'a listed process that ended is left out'
$script:listedId = $PID
$script:ownerThrows = $false
# The account asked for: found; with another start time than the one listed (an id reused): not.
$script:ownerAnswer = [pscustomobject]@{ ReturnValue = 0; Sid = $me }
Check (@(Get-ServiceProcesses @($me)).Count -eq 1) 'a listed process of the account is found'
Check (@(Get-ServiceProcesses @($BopLS)).Count -eq 0) "another account's is not"
$script:created = $self.StartTime.AddMinutes(-5)
Check (@(Get-ServiceProcesses @($me)).Count -eq 0) 'a process that got a listed id later (another start time) is not the one listed'
Remove-Item Function:\Get-CimInstance, Function:\Invoke-CimMethod
# A local account as the Service Control Manager writes it (.\name) resolves to its SID.
$who = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
if ($who -like "$env:COMPUTERNAME\*") {
    Check ((Get-StartNameSid ('.\' + $who.Split('\')[1])) -eq $me) ".\$($who.Split('\')[1]) is $me"
} else {
    Write-Output "skipped: .\name (this account, $who, is not a local one)"
}
Check ((Get-StartNameSid 'LocalSystem') -eq $BopSY) 'LocalSystem is SYSTEM'

# A release folder in -NamedBase's installs (an install dir in a profile is refused; a folder of
# its own, so no name meets the other folders the cases make there): a stand-in service exe
# (-CheckOnly never runs it) and, with -Config, a config beside it (an earlier install's layout).
# (Made after -NamedBase, which must be made protected first: under the system drive's root it
# would inherit Authenticated Users' Modify.)
$Installs = Join-Path $NamedBase 'installs'
function New-InstallDir([string]$Name, [hashtable]$Config = $null) {
    $dir = Join-Path $Installs $Name
    New-Item -ItemType Directory -Path $dir | Out-Null
    Set-Content -LiteralPath (Join-Path $dir 'blue-onyx-prism-service.exe') -Value 'not a real exe'
    if ($Config) { Set-Content -LiteralPath (Join-Path $dir 'blue_onyx_prism_config_service.json') -Value ($Config | ConvertTo-Json) }
    return $dir
}
# A data root under -NamedBase (as an administrator makes it: protected) with a config naming it
# as download_dir and its cache folder as cache_dir unless -Config names them.
function New-DataRoot([string]$Name, [hashtable]$Config = @{}) {
    $root = Join-Path $NamedBase "root-$Name"
    New-BopProtectedFolder $root ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $c = @{} + $Config
    if (-not $c.ContainsKey('download_dir')) { $c['download_dir'] = $root }
    if (-not $c.ContainsKey('cache_dir')) { $c['cache_dir'] = Join-Path $root 'cache' }
    Set-Content -LiteralPath (Join-Path $root 'blue_onyx_prism_config_service.json') -Value ($c | ConvertTo-Json)
    return $root
}
if (@(Get-BopAdminAccounts) -notcontains $me) {
    Write-Output "skipped: install_service.ps1 -CheckOnly cases ($me is not in Administrators)"
} else {
    # Folders the config names and the data roots, outside every profile (anything in one is
    # refused by name).
    New-BopProtectedFolder $NamedBase ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    Check (Test-Path -LiteralPath $NamedBase) "the folder for named paths was made ($NamedBase)"
    New-Item -ItemType Directory -Path $Installs | Out-Null
    # A run with a new install dir and a data root whose config is $Config.
    function Invoke-RootCheck([string]$Name, [hashtable]$Config, [string]$Shell = '') {
        return Invoke-Check (New-InstallDir "svc-$Name") $Shell (New-DataRoot $Name $Config)
    }

    $dir = New-InstallDir 'svc[1] ok'
    $r = Invoke-Check $dir
    Check ($r.Code -eq 0 -and $r.Text -match 'Checks passed' -and $r.Text -match 'nothing was changed' -and $r.Text -match 'to be made') "an install dir only administrators can change passes, [ ] in its name too, with a new data root ($($r.Text))"
    Check (-not (Test-Path -LiteralPath (Join-Path $dir 'auth')) -and -not (Test-Path -LiteralPath (Join-Path $NamedBase 'root-svc[1] ok'))) '-CheckOnly makes nothing'

    # S1d review: never in the users' profiles (an administrator's own included: the walk trusts
    # the administrators' accounts), never relative, never by a short 8.3 name.
    $inProfile = Join-Path $Base 'svc-in-profile-dir'
    New-Item -ItemType Directory -Path $inProfile | Out-Null
    Set-Content -LiteralPath (Join-Path $inProfile 'blue-onyx-prism-service.exe') -Value 'not a real exe'
    # By its long name: a runner's TEMP is C:\Users\RUNNER~1\..., which the short-name rule refuses first.
    $inProfile = Get-LongPath $inProfile
    $r = Invoke-Check $inProfile '' (Join-Path $NamedBase 'root-in-profile')
    Check ($r.Code -ne 0 -and $r.Text -match "install dir .* is in .*, the users' profiles") "an install dir in a profile is refused ($($r.Text))"
    $r = Invoke-Check 'svc-relative' '' (Join-Path $NamedBase 'root-relative')
    Check ($r.Code -ne 0 -and $r.Text -match 'install dir svc-relative is not a full path') "a relative install dir is refused ($($r.Text))"
    $longDir = New-InstallDir 'svc-with-a-long-name'
    $shortDir = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($longDir).ShortPath
    if ($shortDir -ieq $longDir) {
        Write-Output 'skipped: the 8.3 install dir case (no short names on this volume)'
    } else {
        $r = Invoke-Check $shortDir '' (Join-Path $NamedBase 'root-short')
        Check ($r.Code -ne 0 -and $r.Text -match 'short \(8\.3\) name; pass its full name') "an install dir given by its short name is refused ($($r.Text))"
    }

    # S1d: an earlier version's layout (config or data beside the exe) is refused before any
    # change, with the steps by hand; a fresh release's empty models folder is no such layout.
    # (An earlier service's folder, named by its ImagePath, needs a registered service: the zip
    # smoke test.)
    $dir = New-InstallDir 'svc-earlier-here' @{ port = 32168 }
    New-Item -ItemType Directory -Path (Join-Path $dir 'dataset\cam') -Force | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'svc-earlier-here holds blue_onyx_prism_config_service\.json, dataset: the config and data of an install made by an earlier version' -and $r.Text -match 'This version moves nothing' -and $r.Text -match 'uninstall_service\.ps1' -and $r.Text -match '/E /XJD /XJF' -and $r.Text -match 'says STOPPED' -and $r.Text -match '--remove-data-folder' -and $r.Text -match 'Never copy openvino, onnxruntime, tools, cache or auth' -and $r.Text -match 'install_service\.ps1 -NoStart again' -and $r.Text -match 'user add' -and $r.Text -match 'Upgrading an archive install') "an install dir holding an earlier install's config and data is refused with the steps by hand ($($r.Text))"
    Check ((Test-Path -LiteralPath (Join-Path $dir 'blue_onyx_prism_config_service.json')) -and (Test-Path -LiteralPath (Join-Path $dir 'dataset\cam')) -and -not (Test-Path -LiteralPath (Join-Path $NamedBase 'root-svc-earlier-here'))) 'the refusal moved and made nothing'
    foreach ($n in @('models', 'auth', 'training')) {
        $dir = New-InstallDir "svc-earlier-$n"
        New-Item -ItemType Directory -Path (Join-Path $dir $n) | Out-Null
        Set-Content -LiteralPath (Join-Path $dir "$n\x.txt") -Value 'x'
        $r = Invoke-Check $dir
        Check ($r.Code -ne 0 -and $r.Text -match "holds ${n}: the config and data of an install made by an earlier version") "an install dir holding $n is refused as an earlier layout ($($r.Text))"
    }
    $dir = New-InstallDir 'svc-empty-models'
    foreach ($n in @('models', 'dataset', 'auth', 'training')) { New-Item -ItemType Directory -Path (Join-Path $dir $n) | Out-Null }
    $r = Invoke-Check $dir
    Check ($r.Code -eq 0) "a release's empty models folder passes, and so do empty dataset, auth and training folders ($($r.Text))"
    # A config alone, with no service: most likely the CLI run there without --config.
    $dir = New-InstallDir 'svc-cli-config'
    Set-Content -LiteralPath (Join-Path $dir 'blue_onyx_prism_config.json') -Value '{}'
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'holds blue_onyx_prism_config\.json, a config beside the program \(perhaps from running blue-onyx-prism\.exe without --config\): move it away') "a config alone in the install dir is named as the CLI's ($($r.Text))"
    # An auth junction there: refused as an earlier layout, its target left alone.
    $dir = New-InstallDir 'svc-auth-link'
    & cmd.exe /d /c mklink /J "$(Join-Path $dir 'auth')" "$target" | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'holds auth: the config and data' -and (Test-Path -LiteralPath (Join-Path $target 'keep.txt'))) "an auth junction in the install dir is refused, its target kept ($($r.Text))"
    & cmd.exe /d /c rmdir "$(Join-Path $dir 'auth')" | Out-Null
    # The service's grant on the install dir (an earlier install's): another writer.
    $dir = New-InstallDir 'svc-granted-here'
    & icacls.exe $dir /grant '*S-1-5-19:(OI)(CI)M' /Q | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'install dir .* cannot be used safely' -and $r.Text -match 'Program Files') "an install dir granting the service permissions is refused ($($r.Text))"

    # The data root's config with a second name (a hard link) would carry the service's grant
    # to that name.
    $hlRoot = New-DataRoot 'hardlinked-config'
    New-Item -ItemType HardLink -Path (Join-Path $NamedBase 'hardlinked-other.json') -Target (Join-Path $hlRoot 'blue_onyx_prism_config_service.json') | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-hardlinked-config') '' $hlRoot
    Check ($r.Code -ne 0 -and $r.Text -match 'another name \(a hard link\)') "a hard-linked config in the data root is refused ($($r.Text))"

    $dir = New-InstallDir 'svc-open'
    & icacls.exe $dir /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'install dir .* cannot be used safely' -and $r.Text -match 'Program Files') "an install dir every user can write is refused ($($r.Text))"

    # S1d B1: the data root's config names the data root as download_dir, never a folder of its own.
    $own = Join-Path $NamedBase 'own-data'
    New-BopProtectedFolder $own ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $r = Invoke-RootCheck 'own-dd' @{ download_dir = $own }
    Check ($r.Code -ne 0 -and $r.Text -match "names the download_dir $([regex]::Escape($own)), not the data root") "a data root config naming another download_dir is refused, its value named ($($r.Text))"
    # A data root other than %ProgramData%\BlueOnyxPrism passes the name rule (GroupPolicy holds
    # the machine's logon scripts).
    $gp = Join-Path $env:SystemRoot 'System32\GroupPolicy'
    $r = Invoke-Check (New-InstallDir 'svc-gp') '' $gp
    Check ($r.Code -ne 0 -and $r.Text -match "data root .*GroupPolicy is in .*, a folder of Windows") "a -DataRoot in the Windows folder is refused ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-in-profile') '' (Join-Path $Base 'profile-root')
    Check ($r.Code -ne 0 -and $r.Text -match 'data root .* is in ') "a -DataRoot in a user profile is refused ($($r.Text))"

    $taken = New-DataRoot 'cfg'
    $dir = New-InstallDir 'svc-root-cfg'
    Set-Content -LiteralPath (Join-Path $taken 'blue_onyx_prism_config_service.json') -Value '{ "port": 32168 }'
    $r = Invoke-Check $dir '' $taken
    Check ($r.Code -ne 0 -and $r.Text -match 'names no download_dir') "a data root config without download_dir is refused ($($r.Text))"
    Set-Content -LiteralPath (Join-Path $taken 'blue_onyx_prism_config_service.json') -Value (@{ download_dir = $taken } | ConvertTo-Json)
    $r = Invoke-Check $dir '' $taken
    Check ($r.Code -ne 0 -and $r.Text -match 'names no cache_dir, so the service would keep its model cache in the install dir') "a data root config without cache_dir (the service's default is beside its exe) is refused ($($r.Text))"
    Set-Content -LiteralPath (Join-Path $taken 'blue_onyx_prism_config_service.json') -Value (@{ download_dir = $taken; cache_dir = '' } | ConvertTo-Json)
    $r = Invoke-Check $dir '' $taken
    Check ($r.Code -eq 0) "a data root config naming the data root, with no cache, passes: a second run ($($r.Text))"
    Set-Content -LiteralPath (Join-Path $taken 'blue_onyx_prism_config_service.json') -Value (@{ download_dir = $taken; cache_dir = (Join-Path $taken 'cache') } | ConvertTo-Json)
    $r = Invoke-Check $dir '' $taken
    Check ($r.Code -eq 0) "a data root config naming the data root and a cache in it passes ($($r.Text))"
    $r = Invoke-Check $dir '' (Join-Path $dir 'data')
    Check ($r.Code -ne 0 -and $r.Text -match 'data root .* in it or above it') "a data root in the install dir is refused ($($r.Text))"
    $r = Invoke-Check $dir '' (Split-Path -Parent $dir)
    Check ($r.Code -ne 0 -and $r.Text -match 'data root .* in it or above it') "a data root above the install dir is refused ($($r.Text))"
    Set-Content -LiteralPath (Join-Path $taken 'blue_onyx_prism_config_service.json') -Value '{ not json'
    $r = Invoke-Check $dir '' $taken
    Check ($r.Code -ne 0 -and $r.Text -match 'cannot be read as JSON') "a data root config that is not JSON is refused ($($r.Text))"

    # The folders the data root's config names.
    $namedTarget = Join-Path $NamedBase 'target'
    New-Item -ItemType Directory -Path $namedTarget | Out-Null
    $namedLink = Join-Path $NamedBase 'link'
    & cmd.exe /d /c mklink /J "$namedLink" "$namedTarget" | Out-Null
    $r = Invoke-RootCheck 'models-real' @{ models_dir = $namedTarget }
    Check ($r.Code -eq 0) "a models_dir that is a real folder passes ($($r.Text))"
    $r = Invoke-RootCheck 'models-link' @{ models_dir = $namedLink }
    Check ($r.Code -ne 0 -and $r.Text -match 'models_dir .* is a link') "a models_dir that is a junction is refused ($($r.Text))"

    # S1c L6: the folders the config names get Modify, so they pass the data root's rule first.
    $r = Invoke-RootCheck 'log-windows' @{ log_path = $env:SystemRoot }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* is in .*, a folder of Windows, of all programs or of the users') "a log_path in the Windows folder is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-system32' @{ save_image_path = (Join-Path $env:SystemRoot 'System32\bop') }
    Check ($r.Code -ne 0 -and $r.Text -match 'save_image_path .* is in .*, a folder of Windows') "a save_image_path below the Windows folder is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-programdata' @{ cache_dir = $env:ProgramData }
    Check ($r.Code -ne 0 -and $r.Text -match 'cache_dir .* is in .*, a folder of Windows, of all programs or of the users') "a cache_dir that is ProgramData is refused ($($r.Text))"
    # S1c S1: below those folders too. The all-users StartUp folder (owned by SYSTEM, written by
    # SYSTEM and Administrators only) passes the owner and ancestor rule, yet every logon runs it.
    $startUp = Join-Path $env:ProgramData 'Microsoft\Windows\Start Menu\Programs\StartUp'
    $r = Invoke-RootCheck 'log-startup' @{ log_path = $startUp }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* is in .*, a folder of Windows, of all programs or of the users') "a log_path in the all-users StartUp folder is refused ($($r.Text))"
    $vendor = Join-Path $env:ProgramData "Microsoft\bop-plugins-$([guid]::NewGuid().ToString('N'))"
    $r = Invoke-RootCheck 'save-vendor' @{ save_image_path = $vendor }
    Check ($r.Code -ne 0 -and $r.Text -match 'save_image_path .* is in ' -and -not (Test-Path -LiteralPath $vendor)) "a new save_image_path in a vendor's ProgramData folder is refused ($($r.Text))"
    $r = Invoke-RootCheck 'cache-progfiles' @{ cache_dir = (Join-Path ${env:ProgramFiles} "bop-plugins-$([guid]::NewGuid().ToString('N'))") }
    Check ($r.Code -ne 0 -and $r.Text -match 'cache_dir .* is in ') "a cache_dir in Program Files is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-appdata' @{ log_path = (Join-Path $NamedBase 'AppData\logs') }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* has a folder named AppData') "a log_path through a folder named AppData is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-startmenu' @{ log_path = (Join-Path $NamedBase 'Start Menu') }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* has a folder named Start Menu') "a log_path named Start Menu is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-profile' @{ log_path = (Join-Path $Base 'svc-profile-logs') }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* is in ') "a log_path in a user profile is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-short' @{ log_path = (Join-Path $NamedBase 'PROGRA~3\logs') }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* short \(8\.3\) name') "a log_path with a short name is refused ($($r.Text))"
    $r = Invoke-RootCheck 'log-self' @{ log_path = '.' }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* is the install dir or the data root') "a log_path that is the install dir is refused ($($r.Text))"
    $open = Join-Path $NamedBase 'svc-log-open'
    New-Item -ItemType Directory -Path $open | Out-Null
    & icacls.exe $open /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
    $r = Invoke-RootCheck 'log-open' @{ log_path = $open }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .* cannot be used safely') "a log_path every user can write is refused ($($r.Text))"
    $new = Join-Path $NamedBase 'svc-log-new'
    $r = Invoke-RootCheck 'log-new' @{ log_path = $new }
    Check ($r.Code -eq 0 -and -not (Test-Path -LiteralPath $new)) "a new log_path passes and is not made by -CheckOnly ($($r.Text))"
    $r = Invoke-RootCheck 'log-noparent' @{ log_path = (Join-Path $NamedBase 'missing\logs') }
    Check ($r.Code -ne 0 -and $r.Text -match 'the folder above log_path') "a log_path whose parent is missing is refused ($($r.Text))"
    # S1d: a relative cache_dir names the install dir, where the service gets nothing.
    $r = Invoke-RootCheck 'cache-inside' @{ cache_dir = 'cache' }
    Check ($r.Code -ne 0 -and $r.Text -match 'cache_dir .* is in the install dir') "a cache_dir in the install dir is refused ($($r.Text))"
    $inData = Join-Path $NamedBase 'root-log-in-data'
    $r = Invoke-RootCheck 'log-in-data' @{ log_path = (Join-Path $inData 'AppData') }
    Check ($r.Code -eq 0) "a log_path inside the data root follows the data root's rule, not the name rule ($($r.Text))"

    # S1c review B1: a folder inside the data root is checked for links all the way down from
    # it, not only at its end.
    $jTarget = Join-Path $NamedBase 'jtarget'
    New-Item -ItemType Directory -Path (Join-Path $jTarget 'logs') | Out-Null
    New-Item -ItemType Directory -Path (Join-Path $jTarget 'models') | Out-Null
    $jData = New-DataRoot 'data-j' @{ models_dir = 'j\models' }
    & cmd.exe /d /c mklink /J "$(Join-Path $jData 'j')" "$jTarget" | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-models-junction') '' $jData
    Check ($r.Code -ne 0 -and $r.Text -match 'models_dir .* link') "a models_dir below a junction in the data root is refused ($($r.Text))"
    $r = Invoke-RootCheck 'models-in-data' @{ models_dir = 'models' }
    Check ($r.Code -eq 0) "a models_dir with no link on its way passes ($($r.Text))"

    # S1c review S3: an existing folder the config names must be protected as the data root is, or
    # empty (the script protects it then); an administrator's folder that inherits and holds files
    # (C:\inetpub\wwwroot, say) is refused.
    $inherit = Join-Path $NamedBase 'svc-inherit'
    New-Item -ItemType Directory -Path $inherit | Out-Null
    Set-Content -LiteralPath (Join-Path $inherit 'index.html') -Value 'x'
    $r = Invoke-RootCheck 'log-inherit' @{ save_image_path = $inherit }
    Check ($r.Code -ne 0 -and $r.Text -match 'save_image_path .* not protected' -and $r.Text -match 'new folder') "an existing save_image_path that inherits and holds files is refused ($($r.Text))"
    $empty = Join-Path $NamedBase 'svc-empty'
    New-Item -ItemType Directory -Path $empty | Out-Null
    $emptyBefore = Sddl $empty
    $r = Invoke-RootCheck 'log-empty' @{ save_image_path = $empty }
    Check ($r.Code -eq 0 -and $r.Text -match 'to be protected') "an existing empty save_image_path passes, to be protected ($($r.Text))"
    Check ((Sddl $empty) -ceq $emptyBefore) '-CheckOnly leaves its permissions'
    # S1d review: one that holds files is granted only when its DACL names the service already
    # (this script's grant on an earlier run); a protected administrators' folder (one a SYSTEM
    # task runs from, say) is not the service's to change.
    $prot = Join-Path $NamedBase 'svc-protected'
    New-BopProtectedFolder $prot ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    Set-Content -LiteralPath (Join-Path $prot 'old.log') -Value 'x'
    $r = Invoke-RootCheck 'log-protected' @{ log_path = $prot }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .*svc-protected holds files and its permissions do not name the service') "an existing protected log_path with files that is not the service's is refused ($($r.Text))"
    $ours = Join-Path $NamedBase 'svc-ours'
    New-BopProtectedFolder $ours ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;$BopSvc)")
    Set-Content -LiteralPath (Join-Path $ours 'old.log') -Value 'x'
    $r = Invoke-RootCheck 'log-ours' @{ log_path = $ours }
    Check ($r.Code -eq 0) "an existing protected log_path with files whose DACL names the service passes ($($r.Text))"
    $protEmpty = Join-Path $NamedBase 'svc-protected-empty'
    New-BopProtectedFolder $protEmpty ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $r = Invoke-RootCheck 'log-protected-empty' @{ log_path = $protEmpty }
    Check ($r.Code -eq 0) "an existing empty protected log_path passes ($($r.Text))"
    # The collect and training folders too (relative ones against the data root).
    $r = Invoke-RootCheck 'collect-profile' @{ collect = @{ dir = (Join-Path $Base 'svc-profile-dataset') } }
    Check ($r.Code -ne 0 -and $r.Text -match 'collect\.dir .* is in ') "a collect.dir in a user profile is refused ($($r.Text))"
    $r = Invoke-RootCheck 'review-protected' @{ collect = @{ review_dir = $prot } }
    Check ($r.Code -ne 0 -and $r.Text -match 'collect\.review_dir .* do not name the service') "a collect.review_dir that is not the service's is refused ($($r.Text))"
    $r = Invoke-RootCheck 'training-open' @{ training = @{ dir = $open } }
    Check ($r.Code -ne 0 -and $r.Text -match 'training\.dir .* cannot be used safely') "a training.dir every user can write is refused ($($r.Text))"
    $r = Invoke-RootCheck 'training-inside' @{ training = @{ dir = 'runs' } }
    Check ($r.Code -eq 0) "a relative training.dir is in the data root and follows its rule ($($r.Text))"
    # S1d review 3: the grant must be the service's Modify that files and folders inherit; a
    # read-only entry naming it is no earlier grant.
    $readOnly = Join-Path $NamedBase 'svc-read-only'
    New-BopProtectedFolder $readOnly ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;$BopSvc)")
    Set-Content -LiteralPath (Join-Path $readOnly 'old.log') -Value 'x'
    $r = Invoke-RootCheck 'log-read-only' @{ log_path = $readOnly }
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .*svc-read-only holds files and its permissions do not') "a log_path with files whose DACL gives the service only read is refused ($($r.Text))"
    # No folder the config names in auth or tools\hf.
    $r = Invoke-RootCheck 'log-in-auth' @{ log_path = 'auth\logs' }
    Check ($r.Code -ne 0) "a relative log_path resolves against the install dir, so it is refused there ($($r.Text))"
    $authLogs = New-DataRoot 'log-in-auth-abs'
    $c = @{ download_dir = $authLogs; cache_dir = (Join-Path $authLogs 'cache'); log_path = (Join-Path $authLogs 'auth\logs') }
    Set-Content -LiteralPath (Join-Path $authLogs 'blue_onyx_prism_config_service.json') -Value ($c | ConvertTo-Json)
    $r = Invoke-Check (New-InstallDir 'svc-log-in-auth-abs') '' $authLogs
    Check ($r.Code -ne 0 -and $r.Text -match 'log_path .*auth\\logs is in .*auth, which holds the accounts') "a log_path in auth is refused ($($r.Text))"
    $r = Invoke-RootCheck 'collect-in-hf' @{ collect = @{ dir = 'tools\hf\x' } }
    Check ($r.Code -ne 0 -and $r.Text -match 'collect\.dir .*tools\\hf') "a collect.dir in tools\hf is refused ($($r.Text))"
    # Keys in another case: the service would not read them.
    $r = Invoke-RootCheck 'key-case' @{ Log_Path = (Join-Path $NamedBase 'svc-key-case-logs') }
    Check ($r.Code -ne 0 -and $r.Text -match 'names Log_Path, which the service does not read') "a key in another case is refused ($($r.Text))"
    $caseRoot = New-DataRoot 'key-case-twice'
    Set-Content -LiteralPath (Join-Path $caseRoot 'blue_onyx_prism_config_service.json') -Value ('{ "download_dir": "' + $caseRoot.Replace('\', '\\') + '", "cache_dir": "", "Cache_Dir": "x" }')
    $r = Invoke-Check (New-InstallDir 'svc-key-case-twice') '' $caseRoot
    Check ($r.Code -ne 0 -and $r.Text -match 'cannot be read as JSON') "two keys that differ only in case are refused ($($r.Text))"
    # The data root's walk: a link where data is copied, and LocalService below the root.
    $linked = New-DataRoot 'linked-dataset'
    New-Item -ItemType Directory -Path (Join-Path $linked 'dataset') | Out-Null
    & cmd.exe /d /c mklink /J "$(Join-Path $linked 'dataset\cam')" "$(Join-Path $NamedBase 'svc-protected')" | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-linked-dataset') '' $linked
    Check ($r.Code -ne 0 -and $r.Text -match 'holds a junction, symbolic link or other reparse point:' -and $r.Text -match 'dataset\\cam') "a junction in the data root's dataset is refused ($($r.Text))"
    & cmd.exe /d /c rmdir "$(Join-Path $linked 'dataset\cam')" | Out-Null
    $lsBelow = New-DataRoot 'ls-below'
    New-BopProtectedFolder (Join-Path $lsBelow 'auth') ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    New-BopProtectedFolder (Join-Path $lsBelow 'auth\tls') ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;LS)")
    $r = Invoke-Check (New-InstallDir 'svc-ls-below') '' $lsBelow
    Check ($r.Code -ne 0 -and $r.Text -match 'let other accounts than administrators, SYSTEM and the service in' -and $r.Text -match 'auth\\tls: gives .*S-1-5-19' -and $r.Text -match 'new -DataRoot') "a protected folder below the data root naming LocalService is refused ($($r.Text))"
    # A file (not a folder) with an entry for LocalService.
    $lsFile = New-DataRoot 'ls-file'
    New-Item -ItemType Directory -Path (Join-Path $lsFile 'dataset') | Out-Null
    Set-Content -LiteralPath (Join-Path $lsFile 'dataset\f.json') -Value 'x'
    & icacls.exe (Join-Path $lsFile 'dataset\f.json') /grant '*S-1-5-19:M' /Q | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-ls-file') '' $lsFile
    Check ($r.Code -ne 0 -and $r.Text -match 'dataset\\f\.json: gives .*S-1-5-19') "a file below the data root naming LocalService is refused ($($r.Text))"
    # Permissions that cannot be read: the walk fails closed. OWNER RIGHTS leaves the owner (this
    # account or Administrators) no READ_CONTROL, and only SYSTEM has the rest.
    $unread = New-DataRoot 'unreadable'
    New-Item -ItemType Directory -Path (Join-Path $unread 'dataset') | Out-Null
    $hidden = Join-Path $unread 'dataset\hidden.json'
    Set-Content -LiteralPath $hidden -Value 'x'
    $fs = New-Object System.Security.AccessControl.FileSecurity
    $fs.SetSecurityDescriptorSddlForm('D:P(A;;FA;;;SY)(A;;0x1;;;OW)', [System.Security.AccessControl.AccessControlSections]::Access)
    $fi = New-Object System.IO.FileInfo($hidden)
    if ($BopAclExtensions) { $BopAclExtensions::SetAccessControl($fi, $fs) } else { $fi.SetAccessControl($fs) }
    $r = Invoke-Check (New-InstallDir 'svc-unreadable') '' $unread
    Check ($r.Code -ne 0 -and $r.Text -match 'could not be read through' -and $r.Text -notmatch 'Checks passed') "permissions the walk cannot read refuse ($($r.Text))"
    [System.IO.File]::Delete($hidden)
    # A junction anywhere below the data root is refused; inside tools (uv's) it is not.
    $elsewhere = New-DataRoot 'link-elsewhere'
    New-Item -ItemType Directory -Path (Join-Path $elsewhere 'notes') | Out-Null
    & cmd.exe /d /c mklink /J "$(Join-Path $elsewhere 'notes\j')" "$(Join-Path $NamedBase 'svc-protected')" | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-link-elsewhere') '' $elsewhere
    Check ($r.Code -ne 0 -and $r.Text -match 'holds a junction, symbolic link or other reparse point:' -and $r.Text -match 'notes\\j') "a junction outside the copied folders is refused too ($($r.Text))"
    & cmd.exe /d /c rmdir "$(Join-Path $elsewhere 'notes\j')" | Out-Null
    $inTools = New-DataRoot 'link-in-tools'
    New-Item -ItemType Directory -Path (Join-Path $inTools 'tools\uv') -Force | Out-Null
    & cmd.exe /d /c mklink /J "$(Join-Path $inTools 'tools\uv\j')" "$(Join-Path $NamedBase 'svc-protected')" | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-link-in-tools') '' $inTools
    Check ($r.Code -eq 0 -and $r.Text -match 'Checked \d+ files and folders') "a junction inside tools passes ($($r.Text))"
    & cmd.exe /d /c rmdir "$(Join-Path $inTools 'tools\uv\j')" | Out-Null
    # -Account LocalService or NetworkService: refused up front (shared accounts).
    foreach ($acct in @('"NT AUTHORITY\LocalService"', 'LocalService', '"NT AUTHORITY\NETWORK SERVICE"', 'NetworkService')) {
        $r = Invoke-Check (New-InstallDir "svc-acct-$($acct.Replace('"', '').Replace('\', '-').Replace(' ', '-'))") '' '' "-Account $acct"
        Check ($r.Code -ne 0 -and $r.Text -match 'an account Windows services share') "-Account $acct is refused ($($r.Text))"
    }

    # S1c review S4: only plain drive paths, in powershell.exe and, when installed, pwsh 7.
    $shells = @('') + @($pwsh | Where-Object { $_ })
    if (-not $pwsh) { Write-Output 'skipped: the -CheckOnly path cases under PowerShell 7 (not installed)' }
    $rooted = '\' + $NamedBase.Substring(3)
    $caseNo = 0
    foreach ($sh in $shells) {
        $tag = if ($sh) { 'pwsh' } else { 'powershell' }
        foreach ($case in @(
                @('log_path', "$env:ProgramData::`$INDEX_ALLOCATION\bop-vendor\plugins", "':' after the drive"),
                @('download_dir', "$rooted\svc-rooted-data", 'relative to the current drive'),
                @('log_path', ($rooted.Replace('\', '/') + '/svc-rooted-logs'), 'relative to the current drive'),
                @('save_image_path', '\\?\C:\bop-device\images', 'device or object path'),
                @('cache_dir', '\\.\C:\bop-device\cache', 'device or object path'),
                @('models_dir', '\??\C:\bop-device\models', 'device or object path'),
                @('download_dir', '\\?\C:\bop-device\data', 'device or object path'))) {
            $key, $value, $why = $case
            $caseNo++
            $r = Invoke-RootCheck "path-$tag-$key-$caseNo" @{ $key = $value } $sh
            Check ($r.Code -ne 0 -and $r.Text -match "$key .*$([regex]::Escape($why))") "$tag refuses $key $value ($($r.Text))"
        }
        $r = Invoke-Check "$Installs\svc[1] ok::`$INDEX_ALLOCATION" $sh
        Check ($r.Code -ne 0 -and $r.Text -match "':' after the drive") "$tag refuses an install dir with a stream name ($($r.Text))"
        $r = Invoke-Check (Join-Path $Installs 'svc[1] ok') $sh (Join-Path $NamedBase "dr-$tag::`$INDEX_ALLOCATION")
        Check ($r.Code -ne 0 -and $r.Text -match "data root .*':' after the drive") "$tag refuses a -DataRoot with a stream name ($($r.Text))"
    }

    # -DataRoot: one that does not exist yet passes and is not made; its parent must exist; an
    # existing one must be protected; never a network path.
    $data = Join-Path $NamedBase 'svc-data-new'
    $r = Invoke-Check (New-InstallDir 'svc-data-new-dir') '' $data
    Check ($r.Code -eq 0 -and $r.Text -match 'to be made' -and -not (Test-Path -LiteralPath $data)) "a -DataRoot that does not exist yet passes and is not made by -CheckOnly ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-data-noparent') '' (Join-Path $NamedBase 'missing\data')
    Check ($r.Code -ne 0 -and $r.Text -match 'does not exist') "a -DataRoot whose parent is missing is refused ($($r.Text))"
    $data = Join-Path $NamedBase 'svc-data-open'
    New-Item -ItemType Directory -Path $data | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-data-open-dir') '' $data
    Check ($r.Code -ne 0 -and $r.Text -match 'data root .* cannot be used safely' -and $r.Text -match 'not protected') "an existing -DataRoot that inherits its permissions is refused ($($r.Text))"
    $data = Join-Path $NamedBase 'svc-data-ok'
    New-BopProtectedFolder $data ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $r = Invoke-Check (New-InstallDir 'svc-data-ok-dir') '' $data
    Check ($r.Code -eq 0) "an existing protected -DataRoot of an administrator passes ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-data-unc') '' '\\server\share\data'
    Check ($r.Code -ne 0 -and $r.Text -match 'data root \\\\server\\share\\data ') "a -DataRoot on a network path is refused ($($r.Text))"
    # S1d review: LocalService in the data root's DACL (an MSI install from before its virtual
    # account) is refused: the script does not rewrite a folder that shared account may write.
    $lsRoot = Join-Path $NamedBase 'svc-data-ls'
    New-BopProtectedFolder $lsRoot ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICIIO;0x1301bf;;;LS)")
    $r = Invoke-Check (New-InstallDir 'svc-data-ls-dir') '' $lsRoot
    Check ($r.Code -ne 0 -and $r.Text -match 'data root .* gives LocalService permissions' -and $r.Text -match 'new -DataRoot') "a data root naming LocalService is refused ($($r.Text))"

    # S1d: a data root holding the program is a program folder.
    $progRoot = New-DataRoot 'holds-scripts'
    New-Item -ItemType Directory -Path (Join-Path $progRoot 'scripts') | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-holds-scripts') '' $progRoot
    Check ($r.Code -ne 0 -and $r.Text -match 'holds scripts, so it is a program folder') "a data root holding scripts is refused ($($r.Text))"

    # S1d: everything below the install dir: no link, no program file with a second name.
    $dir = New-InstallDir 'svc-inner-junction'
    New-Item -ItemType Directory -Path (Join-Path $dir 'sub') | Out-Null
    & cmd.exe /d /c mklink /J "$(Join-Path $dir 'sub\j')" "$target" | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'sub\\j is a junction, symbolic link or other reparse point' -and $r.Text -match 'install dir') "a junction below the install dir is refused ($($r.Text))"
    & cmd.exe /d /c rmdir "$(Join-Path $dir 'sub\j')" | Out-Null
    $dir = New-InstallDir 'svc-linked-dll'
    Set-Content -LiteralPath (Join-Path $dir 'a.dll') -Value 'x'
    New-Item -ItemType HardLink -Path (Join-Path $dir 'b.dll') -Target (Join-Path $dir 'a.dll') | Out-Null
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match '\.dll has a second name') "a hard-linked DLL in the install dir is refused ($($r.Text))"
    # An entry it inherited counts too: a folder made where every user may change what is made
    # (C:\, a share) and moved into the install dir keeps that inherited entry.
    $stale = Join-Path $NamedBase 'stale-parent'
    New-Item -ItemType Directory -Path (Join-Path $stale 'lib') | Out-Null
    & icacls.exe $stale /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
    Set-Content -LiteralPath (Join-Path $stale 'lib\x.dll') -Value 'x'
    $dir = New-InstallDir 'svc-inherited-open'
    Move-Item -LiteralPath (Join-Path $stale 'lib') -Destination (Join-Path $dir 'lib')
    Check ((Sddl (Join-Path $dir 'lib\x.dll')) -match '\(A;ID;0x1301bf;;;AU\)') "the moved file keeps the inherited entry ($(Sddl (Join-Path $dir 'lib\x.dll')))"
    $r = Invoke-Check $dir
    Check ($r.Code -ne 0 -and $r.Text -match 'lib\\x\.dll lets .* change it \(rights 0x1301BF, an entry it inherited\)' -and $r.Text -match 'install dir') "an inherited entry letting every user change a file below the install dir is refused ($($r.Text))"

    # S1d: a runtime folder the config names outside the install dir and the data root passes the
    # data root's rule (the service loads DLLs from it).
    $ovOpen = Join-Path $NamedBase 'ov-inherits'
    New-Item -ItemType Directory -Path $ovOpen | Out-Null
    $r = Invoke-RootCheck 'ov-open' @{ openvino_dir = $ovOpen }
    Check ($r.Code -ne 0 -and $r.Text -match 'openvino_dir .*ov-inherits, a folder the service loads DLLs from, cannot be used safely' -and $r.Text -match 'not protected') "an openvino_dir that inherits its permissions is refused ($($r.Text))"
    $ovOk = Join-Path $NamedBase 'ov-protected'
    New-BopProtectedFolder $ovOk ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $r = Invoke-RootCheck 'ov-ok' @{ onnxruntime_dir = $ovOk }
    Check ($r.Code -eq 0) "an onnxruntime_dir with the data root's permissions passes ($($r.Text))"
    $r = Invoke-RootCheck 'ov-missing' @{ openvino_dir = (Join-Path $NamedBase 'ov-missing') }
    Check ($r.Code -ne 0 -and $r.Text -match 'does not exist') "a missing openvino_dir is refused ($($r.Text))"
    # A config copied from an earlier install, then the second run of the upgrade steps: its
    # openvino_dir in a folder every user can write (planted DLLs) is refused.
    $ovAu = Join-Path $NamedBase 'ov-every-user'
    New-Item -ItemType Directory -Path $ovAu | Out-Null
    & icacls.exe $ovAu /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
    $copied = New-DataRoot 'copied' @{ openvino_dir = $ovAu; port = 32168 }
    $r = Invoke-Check (New-InstallDir 'svc-copied') '' $copied
    Check ($r.Code -ne 0 -and $r.Text -match 'openvino_dir .*ov-every-user, a folder the service loads DLLs from, cannot be used safely') "a copied config's openvino_dir every user can write is refused ($($r.Text))"
    # A runtime folder in a profile ($Base is one), even one only administrators can change: the
    # administrator's own programs could put DLLs there.
    $ovProfile = Join-Path $Base 'ov-profile'
    New-BopProtectedFolder $ovProfile ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)")
    $r = Invoke-RootCheck 'ov-profile' @{ openvino_dir = $ovProfile }
    Check ($r.Code -ne 0 -and $r.Text -match 'openvino_dir .*ov-profile is in .*the users' -and $r.Text -match 'loads DLLs from it') "an openvino_dir in a profile is refused ($($r.Text))"

    # Files and folders the service reads (models, classes, the TLS files, image sets): outside the
    # install dir and the data root, in folders only administrators (and the service) can change.
    function New-JsonRoot([string]$Name, [string]$Body) {
        $root = New-DataRoot $Name
        $j = '{ "download_dir": ' + ($root | ConvertTo-Json) + ', "cache_dir": ' + ((Join-Path $root 'cache') | ConvertTo-Json) + ', ' + $Body + ' }'
        Set-Content -LiteralPath (Join-Path $root 'blue_onyx_prism_config_service.json') -Value $j
        return $root
    }
    function J([string]$Text) { return ($Text | ConvertTo-Json) }
    $readAu = Join-Path $NamedBase 'read-every-user'
    New-Item -ItemType Directory -Path $readAu | Out-Null
    & icacls.exe $readAu /grant '*S-1-5-11:(OI)(CI)M' /Q | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-model-open') '' (New-JsonRoot 'model-open' ('"models": [ { "path": ' + (J "$readAu\m.onnx") + ' } ]'))
    Check ($r.Code -ne 0 -and $r.Text -match 'models\[0\]\.path .*m\.onnx, which the service reads, cannot be used safely') "a model in a folder every user can write is refused ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-model-ok') '' (New-JsonRoot 'model-ok' ('"models": [ { "path": ' + (J "$ovOk\m.onnx") + ', "classes": ' + (J "$ovOk\m.yaml") + ' } ]'))
    Check ($r.Code -eq 0) "a model and classes in a folder only administrators can change pass ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-classes-missing') '' (New-JsonRoot 'classes-missing' ('"models": [ { "path": ' + (J "$ovOk\m.onnx") + ' }, { "path": ' + (J "$ovOk\n.onnx") + ', "classes": ' + (J "$NamedBase\gone\c.yaml") + ' } ]'))
    Check ($r.Code -ne 0 -and $r.Text -match 'models\[1\]\.classes .*gone\\c\.yaml is in .*gone, which does not exist') "classes in a folder that does not exist are refused ($($r.Text))"
    $openFile = Join-Path $ovOk 'open.onnx'
    Set-Content -LiteralPath $openFile -Value 'x'
    & icacls.exe $openFile /grant '*S-1-5-11:M' /Q | Out-Null
    $r = Invoke-Check (New-InstallDir 'svc-file-open') '' (New-JsonRoot 'file-open' ('"models": [ { "path": ' + (J $openFile) + ' } ]'))
    Check ($r.Code -ne 0 -and $r.Text -match 'models\[0\]\.path .*open\.onnx, which the service reads' -and $r.Text -match 'open\.onnx lets') "a model file every user can change is refused ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-tls-open') '' (New-JsonRoot 'tls-open' ('"tls_cert_path": ' + (J "$readAu\c.pem") + ', "tls_key_path": ' + (J "$readAu\k.pem")))
    Check ($r.Code -ne 0 -and $r.Text -match 'tls_cert_path .*c\.pem, which the service reads, cannot be used safely') "a TLS file in a folder every user can write is refused ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-train-sets') '' (New-JsonRoot 'train-sets' ('"training": { "datasets": [ ' + (J $readAu) + ' ] }'))
    Check ($r.Code -ne 0 -and $r.Text -match 'training\.datasets\[0\] .*read-every-user, which the service reads') "a training dataset every user can change is refused ($($r.Text))"
    $r = Invoke-Check (New-InstallDir 'svc-bench-sets') '' (New-JsonRoot 'bench-sets' ('"benchmark": { "datasets": [ "coco-cctv", ' + (J "dir:$readAu") + ' ] }'))
    Check ($r.Code -ne 0 -and $r.Text -match 'benchmark\.datasets\[1\] .*read-every-user, which the service reads') "a benchmark image folder every user can change is refused ($($r.Text))"
}

Write-Output 'all ok'
