<#
.SYNOPSIS
    Tests of scripts\data_folder.ps1 that need no administrator rights: the rule over SDDL text,
    and the MSI's install / remove entry points on temporary folders (owned by the account running
    this, which stands in for Administrators). Run by tests/it/data_folder_script.rs; prints one
    line per check and "all ok" at the end, exits 1 on the first failure. The elevated cases
    (owners that are not the runner, ProgramData itself, the MSI) are in smoke-test.ps1.
.PARAMETER Base
    An empty temporary folder to work in (the caller deletes it).
#>
param([Parameter(Mandatory)][string]$Base)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$script = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\data_folder.ps1'
. $script

function Check([bool]$Ok, [string]$What) {
    if (-not $Ok) { Write-Output "FAILED: $What"; exit 1 }
    Write-Output "ok: $What"
}

$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$rootDacl = Get-BopRootDacl $BopLS -UsersReadFiles
$owners = @($BopBA, $BopSY)
$writers = @($BopBA, $BopSY, $BopLS)
function Problems([string]$Sddl, [switch]$Protected) {
    return @(Get-BopSddlProblems -Sddl $Sddl -Owners $owners -Writers $writers -Protected:$Protected)
}

# --- The rule over SDDL text ------------------------------------------------------------------
Check (@(Problems ("O:BA" + $rootDacl) -Protected).Count -eq 0) 'a root as the MSI makes it passes'
Check (Test-BopSddlExact -Sddl ("O:BA" + $rootDacl) -Dacl $rootDacl) 'and is exact'
$reordered = 'O:SYD:PAI(A;OINP;0x1200a9;;;BU)(A;OICI;0x1301bf;;;LS)(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)'
Check (Test-BopSddlExact -Sddl $reordered -Dacl $rootDacl) 'the order of the entries does not matter'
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
$rootDacl = Get-BopRootDacl $BopLS -UsersReadFiles -Admin $me
$prog = Join-Path $Base 'no-program-folder'
function Install([string]$Root) {
    $out = @(Invoke-BopMsiInstall -Root $Root -ProgramFolder $prog -Owner $me -Owners $mine -Admin $me 6>&1)
    return [pscustomobject]@{ Code = $out[-1]; Text = (($out | Select-Object -SkipLast 1) -join "`n") }
}
function Remove([string]$Root) {
    $out = @(Invoke-BopMsiRemove -Root $Root -Owners $mine -Admin $me 6>&1)
    return [pscustomobject]@{ Code = $out[-1]; Text = (($out | Select-Object -SkipLast 1) -join "`n") }
}
function Sddl([string]$Path) { return Get-BopSddl $Path }

Check (@(Get-BopAncestorProblems -Path (Join-Path $Base 'x') -Trusted $mine).Count -eq 0) 'the temp folder has no unsafe folder above it'

# A new root: made protected, exact, auth in it; Users read the files directly in it only.
$fresh = Join-Path $Base 'fresh'
$r = Install $fresh
Check ($r.Code -eq 0) "a new root is made ($($r.Text))"
Check ($r.Text -match 'made;') 'and says so'
Check (Test-BopSddlExact -Sddl (Sddl $fresh) -Dacl $rootDacl) 'with exactly the root DACL'
Check ((Sddl $fresh) -match "^O:$([regex]::Escape($me))") 'and the owner asked for'
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $fresh 'auth')) -Dacl (Get-BopAuthDacl $BopLS -Admin $me)) 'auth has its own protected DACL'
Set-Content -LiteralPath (Join-Path $fresh 'config.json') -Value '{}'
New-Item -ItemType Directory -Path (Join-Path $fresh 'logs') | Out-Null
Check ((Get-Acl -LiteralPath (Join-Path $fresh 'config.json')).Sddl -match '\(A;ID;0x1200a9;;;BU\)') 'a file in the root inherits Users read'
Check ((Get-Acl -LiteralPath (Join-Path $fresh 'logs')).Sddl -notmatch ';BU\)') 'a subfolder does not'
$r = Install $fresh
Check ($r.Code -eq 0 -and $r.Text -match 'kept;' -and $r.Text -notmatch 'set the permissions') "running again keeps it and changes nothing ($($r.Text))"

# A root of an earlier MSI (protected, Users read everywhere): kept, its DACL made exact.
$earlier = Join-Path $Base 'earlier'
New-BopProtectedFolder $earlier ("O:$me" + "D:PAI(A;OICI;FA;;;$me)(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;LS)(A;OICI;0x1200a9;;;BU)")
New-Item -ItemType Directory -Path (Join-Path $earlier 'tools\hf') | Out-Null
$r = Install $earlier
Check ($r.Code -eq 0 -and $r.Text -match "set the permissions of $([regex]::Escape($earlier))\.") "an earlier MSI's root is kept and made exact ($($r.Text))"
Check (Test-BopSddlExact -Sddl (Sddl $earlier) -Dacl $rootDacl) 'it is exact now'
Check (Test-BopSddlExact -Sddl (Sddl (Join-Path $earlier 'tools\hf')) -Dacl (Get-BopTokenDacl $BopLS -Admin $me)) 'tools\hf has its own protected DACL'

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
$out = @(Invoke-BopMsiInstall -Root $fresh -ProgramFolder $prog -Owner $me -Owners @($BopBA, $BopSY) -Admin $me 6>&1)
Check ($out[-1] -eq 1 -and ($out -join ' ') -match 'is owned by') 'a root owned by another account is refused'

# auth as a junction inside an accepted root: refused.
$withLink = Join-Path $Base 'auth-link'
$r = Install $withLink
Check ($r.Code -eq 0) 'a root for the auth junction case'
& cmd.exe /d /c rmdir "$(Join-Path $withLink 'auth')" | Out-Null
& cmd.exe /d /c mklink /J "$(Join-Path $withLink 'auth')" "$target" | Out-Null
$r = Install $withLink
Check ($r.Code -eq 1 -and $r.Text -match 'auth is a link') "an auth that is a junction is refused ($($r.Text))"
Check ((Sddl $target) -ceq $targetBefore) "the junction's target is untouched"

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
Check ($r.Code -eq 0 -and -not (Test-Path -LiteralPath $fresh)) "an accepted root is deleted ($($r.Text))"
Check (Test-Path -LiteralPath (Join-Path $target 'keep.txt')) 'a junction in it was not followed'

# Constrained Language: setup stops with a message instead of failing half way.
$clm = "`$ExecutionContext.SessionState.LanguageMode = 'ConstrainedLanguage'; . '$script'; Invoke-BopMsiInstall -Root '$(Join-Path $Base 'clm')' -ProgramFolder '$prog'"
$text = (& powershell.exe -NoProfile -NonInteractive -Command $clm) -join ' '
Check ($text -match 'ConstrainedLanguage mode' -and $text -match ' 1$' -and -not (Test-Path -LiteralPath (Join-Path $Base 'clm'))) "Constrained Language stops with a message ($text)"

# As the MSI runs it: powershell.exe -File with -BopMode, output redirected (WixQuietExec), here
# with this test's folders instead of ProgramData.
function Invoke-AsMsi([string]$Arguments) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'
    $psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$script`" $Arguments"
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $proc = [System.Diagnostics.Process]::Start($psi)
    $err = $proc.StandardError.ReadToEndAsync()
    $text = $proc.StandardOutput.ReadToEnd()
    $proc.WaitForExit()
    return [pscustomobject]@{ Code = $proc.ExitCode; Text = $text.Trim(); Errors = $err.Result.Trim() }
}
$asMsi = Join-Path $Base 'as-msi'
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$asMsi`" -BopProgramFolder `"$prog`" -BopOwner $me -BopOwners $me -BopAdmin $me"
Check ($r.Code -eq 0 -and $r.Text -match '^Blue Onyx Prism data folder: .* made;' -and -not $r.Errors) "-BopMode Install makes a root, plain text on stdout ($($r.Text)$($r.Errors))"
Check (Test-BopSddlExact -Sddl (Sddl $asMsi) -Dacl $rootDacl) 'with exactly the root DACL'
$r = Invoke-AsMsi "-BopMode Install -BopRoot `"$old`" -BopProgramFolder `"$prog`" -BopOwner $me -BopOwners $me -BopAdmin $me"
Check ($r.Code -eq 1 -and $r.Text -match '^Blue Onyx Prism setup stopped:') "-BopMode Install exits 1 on a 0.2.0-like root ($($r.Text)$($r.Errors))"
$r = Invoke-AsMsi "-BopMode Remove -BopRoot `"$asMsi`" -BopOwners $me -BopAdmin $me"
Check ($r.Code -eq 0 -and -not (Test-Path -LiteralPath $asMsi)) "-BopMode Remove deletes it ($($r.Text)$($r.Errors))"

Write-Output 'all ok'
