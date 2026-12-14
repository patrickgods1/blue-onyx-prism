<#
.SYNOPSIS
    Tests of scripts\service_layout.ps1, the rules scripts\install_service.ps1 applies to a
    release-archive install, with no administrator rights and no permission, service or registry
    change: the MSI's products as Windows Installer lists them, a service's command line (only a
    quoted full path is read, Get-BopImagePathExe) and the config its arguments name (as
    uninstall_service.ps1 reads it too), an earlier version's layout beside
    an exe (Get-BopOldLayout) and the steps by hand its refusal names, the permission entries that
    let another account change the program (Get-BopOpenAces, inherited ones too), and the walk of
    the install dir (Get-BopProgramTreeProblems) over temporary folders as they are. Run by
    tests/it/service_layout_script.rs in Windows PowerShell and, when installed, PowerShell 7;
    prints one line per check and "all ok" at the end, exits 1 on the first failure. Setting the
    install dir's permissions, and install_service.ps1 itself, run in the elevated
    zip-smoke-test.ps1 (CI).
.PARAMETER Base
    An empty temporary folder to work in (the caller deletes it).
#>
param([Parameter(Mandatory)][string]$Base)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$scripts = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts'
. (Join-Path $scripts 'data_folder.ps1')
. (Join-Path $scripts 'service_layout.ps1')

function Check([bool]$Ok, [string]$What) {
    if (-not $Ok) { Write-Output "FAILED: $What"; exit 1 }
    Write-Output "ok: $What"
}
$me = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
# What a call throws, $null when it throws nothing.
function Get-Thrown([scriptblock]$Call) {
    try { & $Call | Out-Null } catch { return $_.Exception.Message }
    return $null
}

# --- The MSI's products ---------------------------------------------------------------------------
# Windows Installer answers without administrator rights; PowerShell 7 reaches it only through
# InvokeMember. A machine with the MSI installed lists its product code.
$products = @(Get-BopMsiProducts)
Check (@($products | Where-Object { $_ -notmatch '^\{[0-9A-F-]{36}\}$' }).Count -eq 0) "Windows Installer lists the MSI's products as product codes ($($products -join ', '))"

# --- A service's command line (Get-BopImagePathExe) ------------------------------------------------
# Only a quoted full drive path of an .exe with no %, then optionally arguments.
$spaced = Join-Path $Base 'Old Prism'
New-Item -ItemType Directory -Path $spaced | Out-Null
$oldExe = Join-Path $spaced 'blue-onyx-prism-service.exe'
Set-Content -LiteralPath $oldExe -Value 'the old program'
$r = Get-BopImagePathExe "`"$oldExe`" --config `"D:\a b\c.json`""
# GetFullPath spells a short (8.3) name long in Windows PowerShell, not in PowerShell 7 (a runner's
# TEMP is C:\Users\RUNNER~1\...).
$oldExe = [System.IO.Path]::GetFullPath($oldExe)
Check ($r.Exe -ceq $oldExe -and $r.Args -ceq ' --config "D:\a b\c.json"') "a quoted path is the text between the quotes ($($r.Exe) |$($r.Args)|)"
$r = Get-BopImagePathExe '"C:\bop-no-such-folder\blue-onyx-prism-service.exe"'
Check ($r.Exe -ceq 'C:\bop-no-such-folder\blue-onyx-prism-service.exe' -and $r.Args -ceq '') 'a quoted path alone is read whether or not it exists'
$r = Get-BopImagePathExe "  `"$oldExe`"  "
Check ($r.Exe -ceq $oldExe) 'spaces around the line are ignored'
foreach ($case in @(
        @('', 'is empty'),
        @('   ', 'is empty'),
        @("`"$oldExe", 'in double quotes'),
        @("`"$oldExe`"--config x", 'in double quotes'),
        @("$oldExe --config x.json", 'in double quotes'),
        @('C:\bop-no-such-folder\blue-onyx-prism-service.exe', 'in double quotes'),
        @('"%SystemRoot%\System32\svchost.exe" -k x', 'in double quotes'),
        @('"C:\bop\%x%\blue-onyx-prism-service.exe"', 'in double quotes'),
        @('"C:\bop-no-such-folder\service.bat"', 'no .exe'),
        @('\??\C:\bop\blue-onyx-prism-service.exe', 'in double quotes'),
        @("\??\$Base\Old Prism\blue-onyx-prism-service.exe --config x", 'in double quotes'),
        @('"\??\C:\bop\blue-onyx-prism-service.exe"', 'device or object path'),
        @('"\\?\C:\bop\blue-onyx-prism-service.exe"', 'device or object path'),
        @('"\\server\share\blue-onyx-prism-service.exe"', 'network path'),
        @('"\bop\blue-onyx-prism-service.exe"', 'relative to the current drive'),
        @('"C:bop\blue-onyx-prism-service.exe"', "relative to a drive's current folder"),
        @('"blue-onyx-prism-service.exe" --config x', 'no full path with its drive'),
        @('blue-onyx-prism-service.exe --config x', 'in double quotes'))) {
    $line, $want = $case
    $why = Get-Thrown { Get-BopImagePathExe $line }
    Check ($null -ne $why -and $why -match [regex]::Escape($want)) "the command line '$line' is refused: $why"
}

# --- The config a service's arguments name ------------------------------------------------------------
foreach ($case in @(
        @(' --config "C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json"', 'C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json'),
        @(' --config "D:\a b\c.json" --other', 'D:\a b\c.json'),
        @(' --config=D:\x.json', 'D:\x.json'),
        @(' --config D:\x.json --other', 'D:\x.json'),
        @(' --config cfg.json', 'C:\Old\cfg.json'),
        @(' --port 1', ''),
        @('', ''))) {
    $line, $want = $case
    $got = [string](Get-BopConfigArg $line 'C:\Old')
    Check ($got -ceq $want) "the arguments '$line' name the config '$want' ($got)"
}
# uninstall_service.ps1 finds the data root in the command line install_service.ps1 registers,
# with its own pattern (it stands alone): the two read the same file.
$uninstall = [System.IO.File]::ReadAllText((Join-Path $scripts 'uninstall_service.ps1'))
$install = [System.IO.File]::ReadAllText((Join-Path $scripts 'install_service.ps1'))
Check ($uninstall -match "PathName -match '([^']+)'") 'uninstall_service.ps1 reads --config from the service''s command line'
$pattern = $Matches[1]
Check ($install.Contains('$binPath = "`"$exe`" --config `"$cfgFile`""')) 'install_service.ps1 registers "<exe>" --config "<config>"'
foreach ($cfg in @('C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json', 'D:\Blue Onyx\data root\blue_onyx_prism_config_service.json')) {
    $line = "`"C:\Program Files\Blue Onyx Prism\blue-onyx-prism-service.exe`" --config `"$cfg`""
    $ok = $line -match $pattern
    Check ($ok -and $Matches[1] -ceq $cfg -and (Get-BopConfigArg (Get-BopImagePathExe $line).Args 'C:\x') -ceq $cfg) "both read $cfg from $line"
}

# --- An earlier version's layout (Get-BopOldLayout) -------------------------------------------------
$release = Join-Path $Base 'release'
foreach ($d in @('scripts', 'models', 'openvino', 'onnxruntime')) { New-Item -ItemType Directory -Path (Join-Path $release $d) | Out-Null }
Set-Content -LiteralPath (Join-Path $release 'blue-onyx-prism-service.exe') -Value 'x'
Set-Content -LiteralPath (Join-Path $release 'README.md') -Value 'x'
Check (@(Get-BopOldLayout $release).Count -eq 0) 'a fresh release (its models folder empty) is no earlier layout'
Check (@(Get-BopOldLayout (Join-Path $Base 'no-such-folder')).Count -eq 0) 'nor is a folder that is not there'
$empty = Join-Path $Base 'empty-folders'
Copy-Item -LiteralPath $release -Destination $empty -Recurse
foreach ($d in @('dataset', 'auth', 'training')) { New-Item -ItemType Directory -Path (Join-Path $empty $d) | Out-Null }
Check (@(Get-BopOldLayout $empty).Count -eq 0) 'nor are empty dataset, auth and training folders'
$cases = @(
    @('config', { Set-Content -LiteralPath (Join-Path $args[0] 'blue_onyx_prism_config_service.json') -Value '{}' }, 'blue_onyx_prism_config_service.json'),
    @('cli-config', { Set-Content -LiteralPath (Join-Path $args[0] 'blue_onyx_prism_config.json') -Value '{}' }, 'blue_onyx_prism_config.json'),
    @('models', { Set-Content -LiteralPath (Join-Path $args[0] 'models\IPcam-general.onnx') -Value 'x' }, 'models'),
    @('dataset', { New-Item -ItemType Directory -Path (Join-Path $args[0] 'dataset\cam') -Force | Out-Null }, 'dataset'),
    @('auth', { New-Item -ItemType Directory -Path (Join-Path $args[0] 'auth') | Out-Null; Set-Content -LiteralPath (Join-Path $args[0] 'auth\users.json') -Value '{}' }, 'auth'),
    @('training', { Set-Content -LiteralPath (Join-Path $args[0] 'training') -Value 'a file' }, 'training'))
foreach ($case in $cases) {
    $name, $make, $want = $case
    $d = Join-Path $Base "old-$name"
    Copy-Item -LiteralPath $release -Destination $d -Recurse
    & $make $d
    $found = @(Get-BopOldLayout $d)
    Check (($found -join ',') -ceq $want) "$name beside the exe marks an earlier layout ($($found -join ','))"
}
$msg = Get-BopOldLayoutRefusal 'C:\Old Prism' @('blue_onyx_prism_config_service.json', 'dataset') 'C:\ProgramData\BlueOnyxPrism' 'BlueOnyxPrismService'
foreach ($part in @(
        'C:\Old Prism holds blue_onyx_prism_config_service.json, dataset',
        'moves nothing',
        'uninstall_service.ps1',
        'sc.exe delete BlueOnyxPrismService',
        'Extract this release to a new folder',
        '1) As administrator, stop and remove the old service',
        '2) Extract', 'install_service.ps1 -NoStart, which makes the data root C:\ProgramData\BlueOnyxPrism and leaves the service disabled',
        '3) Check that sc.exe query BlueOnyxPrismService says STOPPED, then, as administrator, copy',
        'robocopy "C:\Old Prism\dataset" "C:\ProgramData\BlueOnyxPrism\dataset" /E /XJD /XJF',
        'models[].path, models[].classes and training.datasets',
        '/XD work',
        'C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json',
        'download_dir must be C:\ProgramData\BlueOnyxPrism (without one',
        'allowed_networks', 'detection_clients', 'tls_cert_path', 'tls_key_path', 'onnxruntime_dir', 'openvino_dir',
        'Never copy openvino, onnxruntime, tools, cache or auth',
        '4) Run scripts\install_service.ps1 -NoStart again',
        '--config "C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json" user add',
        'cache_dir C:\ProgramData\BlueOnyxPrism\cache and log_path C:\ProgramData\BlueOnyxPrism\logs',
        'a relative save_image_path named the old folder',
        'new HTTPS certificate and API token',
        '5) Delete the old folder with the new program''s link-safe delete',
        '--remove-data-folder "C:\Old Prism"',
        '6) Sign-in data (auth) is not carried over',
        '7) Run scripts\install_service.ps1 without -NoStart',
        'Upgrading an archive install')) {
    Check ($msg.Contains($part)) "the refusal names '$part'"
}
Check (-not $msg.Contains('Before step 3')) 'no account note without the old service''s account'
# The old service's account (Win32_Service.StartName): its own virtual account and LocalSystem need
# nothing before copying; LocalService (and NetworkService) are taken from the old folder first; a
# named account is disabled and signed out.
foreach ($quiet in @('NT SERVICE\BlueOnyxPrismService', 'LocalSystem', 'NT AUTHORITY\SYSTEM')) {
    $m = Get-BopOldLayoutRefusal 'C:\Old Prism' @('dataset') 'C:\ProgramData\BlueOnyxPrism' 'BlueOnyxPrismService' $quiet
    Check (-not $m.Contains('Before step 3')) "no account note for $quiet"
}
$m = Get-BopOldLayoutRefusal 'C:\Old Prism' @('dataset') 'C:\ProgramData\BlueOnyxPrism' 'BlueOnyxPrismService' 'NT AUTHORITY\LocalService'
Check ($m.Contains('Before step 3: the old service ran as NT AUTHORITY\LocalService, which Windows services that always run share') -and $m.Contains('icacls "C:\Old Prism" /setowner *S-1-5-32-544 /t /c /l') -and $m.Contains('icacls "C:\Old Prism" /remove *S-1-5-19 /t /c /l') -and $m.IndexOf('Before step 3') -lt $m.IndexOf('3) Check')) "LocalService: its entries are removed before copying ($m)"
$m = Get-BopOldLayoutRefusal 'C:\Old Prism' @('dataset') 'C:\ProgramData\BlueOnyxPrism' 'BlueOnyxPrismService' 'NT AUTHORITY\NetworkService'
Check ($m.Contains('/remove *S-1-5-20')) 'NetworkService: likewise, by its SID'
$m = Get-BopOldLayoutRefusal 'C:\Old Prism' @('dataset') 'C:\ProgramData\BlueOnyxPrism' 'BlueOnyxPrismService' '.\camuser'
Check ($m.Contains('Before step 3: the old service ran as .\camuser') -and $m.Contains('Disable that account') -and $m.Contains('sign it out everywhere') -and -not $m.Contains('icacls')) "a named account: disabled and signed out first ($m)"
$msg = Get-BopStrayConfigRefusal 'C:\New Prism' @('blue_onyx_prism_config.json') 'C:\ProgramData\BlueOnyxPrism'
Check ($msg.Contains('C:\New Prism holds blue_onyx_prism_config.json, a config beside the program (perhaps from running blue-onyx-prism.exe without --config): move it away') -and $msg.Contains('Upgrading an archive install')) "a config alone is named as the CLI's ($msg)"

# --- Permission entries that let another account change the program (Get-BopOpenAces) ------------
$writers = @($BopBA, $BopSY, $BopTI, $BopCO)
function Open([string]$Sddl) {
    $o = Get-BopOpenAces (New-Object System.Security.AccessControl.RawSecurityDescriptor($Sddl)) $writers
    if ($null -eq $o) { return 'refused' }
    return (@($o | ForEach-Object { '{0}:{1:X}:{2:X}' -f $_.Sid, $_.Mask, $_.Flags }) -join ' ')
}
# Program Files as Windows sets it, inherited by a folder in it: nothing open.
$programFiles = 'O:SYD:AI(A;ID;FA;;;S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464)(A;CIIOID;GA;;;S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464)(A;ID;0x1301bf;;;SY)(A;OICIIOID;GA;;;SY)(A;ID;0x1301bf;;;BA)(A;OICIIOID;GA;;;BA)(A;ID;0x1200a9;;;BU)(A;OICIIOID;GXGR;;;BU)(A;OICIIOID;GA;;;CO)(A;ID;0x1200a9;;;AC)(A;OICIIOID;GXGR;;;AC)'
Check ((Open $programFiles) -ceq '') "Program Files' inherited entries leave the program to administrators ($(Open $programFiles))"
Check ((Open 'O:BAD:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;BU)(A;OICI;0x20000;;;OW)') -ceq '') 'the install dir as this script sets it: nothing open'
# A tree extracted under C:\ and moved: the Authenticated Users Modify it inherited there stays.
$stale = 'O:BAD:AI(A;ID;FA;;;BA)(A;ID;FA;;;SY)(A;ID;0x1301bf;;;AU)(A;ID;0x1200a9;;;BU)'
Check ((Open $stale) -ceq 'S-1-5-11:1301BF:10') "an inherited Modify for Authenticated Users counts ($(Open $stale))"
$inheritOnly = 'O:BAD:AI(A;ID;FA;;;BA)(A;OICIIOID;GA;;;AU)'
Check ((Open $inheritOnly) -ceq 'S-1-5-11:10000000:1B') "an inherit-only one too: what is made inside gets it ($(Open $inheritOnly))"
Check ((Open 'O:BAD:(D;;FA;;;AU)(A;;FA;;;BA)') -ceq '') 'a deny entry opens nothing'
Check ((Open 'O:BAD:(A;;0x1200a9;;;WD)(A;;FA;;;BA)') -ceq '') 'read and execute for Everyone opens nothing'

# --- The walk of the install dir (Get-BopProgramTreeProblems), on folders as they are ------------
# Every entry here inherits this account's profile permissions: this account, SYSTEM and
# Administrators full control. With this account among the owners and writers the tree passes;
# without it among the writers, the entry each child inherited is what the walk names.
$tree = Join-Path $Base 'tree'
New-Item -ItemType Directory -Path (Join-Path $tree 'lib') | Out-Null
Set-Content -LiteralPath (Join-Path $tree 'blue-onyx-prism-service.exe') -Value 'x'
Set-Content -LiteralPath (Join-Path $tree 'lib\a.txt') -Value 'x'
$owners = @($me, $BopBA, $BopSY)
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -eq 0) "a tree only this account and administrators can change passes ($($p -join '; '))"
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($BopBA, $BopSY))
Check ($p.Count -gt 0 -and ($p -join ' ') -match 'an entry it inherited') "an entry a child inherited counts ($($p[0]))"
# Hard links: a second name of a program file, or a name outside the tree, is refused; two names
# inside it are not.
New-Item -ItemType HardLink -Path (Join-Path $tree 'lib\b.txt') -Target (Join-Path $tree 'lib\a.txt') | Out-Null
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -eq 0) "two names inside the tree pass ($($p -join '; '))"
$short = (New-Object -ComObject Scripting.FileSystemObject).GetFolder($tree).ShortPath
$p = @(Get-BopProgramTreeProblems -Dir $short -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -eq 0) "so they do with the tree named by its short name, $short ($($p -join '; '))"
$outside = Join-Path $Base 'outside'
New-Item -ItemType Directory -Path $outside | Out-Null
New-Item -ItemType HardLink -Path (Join-Path $outside 'c.txt') -Target (Join-Path $tree 'lib\a.txt') | Out-Null
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -gt 0 -and ($p -join ' ') -match 'another name outside the install dir') "a name outside the tree is refused ($($p -join '; '))"
Remove-Item -LiteralPath (Join-Path $outside 'c.txt')
New-Item -ItemType HardLink -Path (Join-Path $tree 'lib\second.exe') -Target (Join-Path $tree 'blue-onyx-prism-service.exe') | Out-Null
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -gt 0 -and ($p -join ' ') -match 'second name \(a hard link\): a program file') "an exe with a second name is refused ($($p -join '; '))"
Remove-Item -LiteralPath (Join-Path $tree 'lib\second.exe')
# A junction anywhere below it (making one changes no permission; the walk never enters it).
New-Item -ItemType Junction -Path (Join-Path $tree 'lib\elsewhere') -Target $outside | Out-Null
$p = @(Get-BopProgramTreeProblems -Dir $tree -Owners $owners -Writers @($me, $BopBA, $BopSY))
Check ($p.Count -gt 0 -and ($p -join ' ') -match 'junction, symbolic link or other reparse point') "a junction in the install dir is refused ($($p -join '; '))"
[System.IO.Directory]::Delete((Join-Path $tree 'lib\elsewhere'))
Check (Test-Path -LiteralPath $outside) 'removing the junction left its target'

# --- The grant on a folder the config names (Test-BopServiceGranted) ------------------------------
$svc = Get-BopServiceSid 'BlueOnyxPrismService'
function Granted([string]$Dacl) { return Test-BopServiceGranted (New-Object System.Security.AccessControl.RawSecurityDescriptor("O:BA$Dacl")) $svc }
Check (Granted "D:P(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;$svc)") "the script's own grant, (OI)(CI)M, is the service's"
Check (Granted "D:P(A;OICI;FA;;;BA)(A;OICIIO;0x1301bf;;;$svc)(A;;0x1201bf;;;$svc)") 'the data root''s split grant (inherit-only Modify) is too'
Check (Granted "D:P(A;OICI;FA;;;$svc)") 'full control is at least Modify'
foreach ($case in @(
        @("D:P(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;$svc)", 'a read-only entry'),
        @("D:P(A;OICI;FA;;;BA)(D;OICI;0x1301bf;;;$svc)", 'a deny entry'),
        @("D:P(A;OICI;FA;;;BA)(A;;0x1301bf;;;$svc)", 'an entry nothing inside inherits'),
        @("D:P(A;OICI;FA;;;BA)(A;CI;0x1301bf;;;$svc)", 'an entry only folders inherit'),
        @("D:AI(A;OICIID;0x1301bf;;;$svc)", 'an inherited entry'),
        @("D:P(A;OICI;0x1301bf;;;S-1-5-19)", 'another account''s Modify'),
        @("D:P(A;OICI;FA;;;BA)", 'no entry for it'))) {
    Check (-not (Granted $case[0])) "$($case[1]) is not the service's grant ($($case[0]))"
}
# --- Who may be let in below the data root (Get-BopUntrustedEntry, acl.rs only_trusted) ----------
$admin = 'S-1-5-21-1-2-3-1001'
$tr = @($BopBA, $BopSY, $BopTI, $svc, $admin)
foreach ($case in @(
        @("D:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)$(Get-BopModifyAces $svc)", "data_folder.ps1's data root and auth (Get-BopRootDacl, Get-BopAuthDacl)"),
        @((Get-BopAuthDacl $svc), 'auth as data_folder.ps1 writes it'),
        @((Get-BopTokenDacl $svc), 'tools\hf as data_folder.ps1 writes it'),
        @((Get-BopRootDacl $svc), "a folder the config names in the data root, as this script makes it"),
        @("D:AI(A;OICI;0x1301bf;;;$svc)(A;OICIID;FA;;;BA)(A;OICIID;FA;;;SY)", "this script's icacls (OI)(CI)M grant"),
        @("D:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;SY)(A;OICI;FA;;;$admin)(A;OICIIO;0x1301bf;;;$svc)(A;;0x1201bf;;;$svc)(A;OICI;0x20000;;;OW)", "the service's private folder made by an administrator's CLI command (private_dir: that account full control)"),
        @("D:AI(A;ID;0x1200a9;;;BU)(A;ID;FA;;;BA)(A;ID;FA;;;SY)(A;ID;0x1301bf;;;$svc)", "a file directly in the data root (Users' inherited read)"),
        @("D:PAI(A;OICIIO;GA;;;CO)(A;OICI;FA;;;BA)", 'CREATOR OWNER inherit-only'),
        @("D:PAI(D;OICI;FA;;;WD)(A;OICI;FA;;;BA)", 'a deny entry'),
        @("D:PAI(A;OICI;0;;;WD)(A;OICI;FA;;;BA)", 'an entry with no rights'))) {
    $why = Get-BopUntrustedEntry $case[0] $tr
    Check ($null -eq $why) "$($case[1]) passes ($why)"
}
foreach ($case in @(
        @("D:PAI(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;LS)", 'S-1-5-19', 'LocalService'),
        @("D:AI(A;OICIIO;0x1301bf;;;S-1-5-19)(A;OICIID;FA;;;BA)", 'S-1-5-19', 'LocalService inherit-only'),
        @("D:PAI(A;OICI;FA;;;BA)(A;;0x1200a9;;;BU)", 'S-1-5-32-545', "Users' read of its own (what is secret below the root stays so)"),
        @("D:AI(A;ID;0x1301bf;;;AU)(A;ID;FA;;;BA)", 'S-1-5-11', "an inherited Modify for Authenticated Users (a file moved in)"),
        @("D:PAI(A;OICI;FA;;;BA)(A;OICI;0x1301bf;;;OW)", 'S-1-3-4', 'OWNER RIGHTS with more than reading the permissions'),
        @("D:PAI(A;OICI;FA;;;BA)(A;;FA;;;CO)", 'S-1-3-0', 'CREATOR OWNER on the object itself'),
        @("D:PAI(A;OICI;FA;;;BA)(A;OICI;FA;;;S-1-5-21-1-2-3-1002)", 'S-1-5-21-1-2-3-1002', 'another account'),
        @('D:NO_ACCESS_CONTROL', 'NULL DACL', 'a NULL DACL'),
        @("D:PAI(A;OICI;FA;;;BA)(XA;OICI;FA;;;LS;(Member_of {SID(BA)}))", '', 'a conditional entry naming LocalService'))) {
    $why = Get-BopUntrustedEntry $case[0] $tr
    Check ($null -ne $why -and $why.Contains($case[1])) "$($case[2]) is refused ($why)"
}

# --- The users' profiles (Get-BopProfileRoots) ------------------------------------------------------
$roots = @(Get-BopProfileRoots)
$mine = ([BopFiles]::LongPath($env:USERPROFILE)).TrimEnd('\')
Check ($roots -contains $mine) "this account's profile is a profile root, from ProfileList ($mine in $($roots -join '; '))"
Check ($roots -contains "$env:SystemDrive\Users") 'and so is %SystemDrive%\Users'

# --- The data root's walk (Get-BopDataRootWalk) ------------------------------------------------------
# Paths as the walk shows them: GetFullPath's spelling (Windows PowerShell's spells a short name
# long, PowerShell 7's keeps it), without \\?\.
function Full([string]$P) { return [System.IO.Path]::GetFullPath($P).TrimEnd('\') }
$root = Join-Path $Base 'data-root'
foreach ($d in @('dataset\cam', 'models', 'tools\uv', 'elsewhere')) { New-Item -ItemType Directory -Path (Join-Path $root $d) -Force | Out-Null }
Set-Content -LiteralPath (Join-Path $root 'dataset\cam\f.json') -Value 'x'
Set-Content -LiteralPath (Join-Path $root 'elsewhere\inside.txt') -Value 'x'
# Folders past 260 characters (a deep train-env, say): read through \\?\ in both PowerShells.
$deep = '\\?\' + (Full $root) + '\tools\uv'
for ($i = 0; $i -lt 6; $i++) { $deep += '\' + ('d' * 50) }
[void][System.IO.Directory]::CreateDirectory($deep)
[System.IO.File]::WriteAllText($deep + '\deep.txt', 'x')
$deepData = '\\?\' + (Full $root) + '\dataset'
for ($i = 0; $i -lt 6; $i++) { $deepData += '\' + ('e' * 50) }
[void][System.IO.Directory]::CreateDirectory($deepData)
[System.IO.File]::WriteAllText($deepData + '\frame.json', 'x')
Check ($deepData.Length -gt 300) "a folder past 260 characters was made ($($deepData.Length))"
# This account's own entries: what a temporary folder inherits from its profile.
$trHere = @($BopBA, $BopSY, $me)
$w = Get-BopDataRootWalk $root $trHere (Join-Path $root 'tools')
Check ($w.Links.Count -eq 0 -and $w.Open.Count -eq 0) "a plain data root has no link and no other account's entry ($($w.Links -join '; ') $($w.Open -join '; '))"
Check ($w.Count -ge 20) "the walk went past 260 characters ($($w.Count) entries)"
New-Item -ItemType Junction -Path (Join-Path $root 'dataset\cam\j') -Target (Join-Path $root 'elsewhere') | Out-Null
New-Item -ItemType Junction -Path (Join-Path $root 'elsewhere\j2') -Target (Join-Path $root 'models') | Out-Null
New-Item -ItemType Junction -Path (Join-Path $root 'tools\uv\j') -Target (Join-Path $root 'elsewhere') | Out-Null
$n = $w.Count
$w = Get-BopDataRootWalk $root $trHere (Join-Path $root 'tools')
$want = @((Full (Join-Path $root 'dataset\cam\j')), (Full (Join-Path $root 'elsewhere\j2'))) | Sort-Object
Check ((($w.Links | Sort-Object) -join '|') -ceq ($want -join '|')) "a junction anywhere below the root is named, one inside tools is not ($($w.Links -join '; '); want $($want -join '; '))"
Check ($w.Count -eq $n + 3) "no junction is entered ($($w.Count) entries, $n before)"
$w = Get-BopDataRootWalk $root $trHere (Join-Path $root 'tools') 1
Check ($w.Links.Count -eq 1) 'at most $Max are named'
New-Item -ItemType Junction -Path (Join-Path $root 'training') -Target (Join-Path $root 'elsewhere') | Out-Null
$w = Get-BopDataRootWalk $root $trHere (Join-Path $root 'tools')
Check ($w.Links -contains (Full (Join-Path $root 'training'))) "a folder of the root that is itself a junction is named ($($w.Links -join '; '))"
# tools itself as a link is named (only what is inside tools may be one).
$w = Get-BopDataRootWalk $root $trHere (Join-Path $root 'models')
Check ($w.Links -contains (Full (Join-Path $root 'tools\uv\j'))) "with another folder skipped, the one in tools is named ($($w.Links -join '; '))"
# Nobody trusted: every entry is another account's, named with its path.
$w = Get-BopDataRootWalk $root @('S-1-5-21-1-2-3-1002') (Join-Path $root 'tools')
Check ($w.Open.Count -eq 5 -and $w.Open[0].StartsWith((Full $root) + '\') -and $w.Open[0].Contains(': gives ')) "permissions letting another account in are named with their path ($($w.Open -join '; '))"
foreach ($j in @('dataset\cam\j', 'elsewhere\j2', 'tools\uv\j', 'training')) { [System.IO.Directory]::Delete((Join-Path $root $j)) }
Check (Test-Path -LiteralPath (Join-Path $root 'elsewhere\inside.txt')) 'removing the junctions left their target'

'all ok'
