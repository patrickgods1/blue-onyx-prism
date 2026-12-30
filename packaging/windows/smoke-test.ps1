#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Install / run / uninstall smoke test for the Blue Onyx Prism MSI (CI; modifies the machine).
    First the installs that must stop with nothing changed (exit 1603, the reason in the log, no
    product, the folder and what was planted in it untouched): another INSTALLFOLDER, a data
    folder another account made first (with a file in it), and a data folder that is a junction.
    Both are planted by a process with Administrators removed from its token (junction-racer.ps1),
    as any local user could. Then:
    1. A fresh install while that process keeps trying to turn the data folder into a junction
       (first shown to convert a folder made the way main's MSI made it, in the same job): it must
       fail with access denied on every try; REMOVEDATA=1 then leaves nothing.
    2. An install, a repair (/fa) and a plain uninstall: the data (a seeded dataset file) stays.
    3. An install over that data (a folder this MSI made) keeps it. The folder is then given a
       0.2.0 ACL (inherited, Users modify, a token in tools\hf): the install stops and changes
       nothing; the README's manual step (rename it to BlueOnyxPrism.old, install, copy the
       dataset back with robocopy /XJ, past a junction planted in it) makes it succeed. KEEPDATA=1 (old scripts) keeps the data, even
       with REMOVEDATA=1.
    4. A Hugging Face token in tools\hf of a trusted folder: the install protects its folder;
       REMOVEDATA=1 removes everything.
    8. An upgrade from a LocalService build (a copy of this MSI whose service runs as
       NT AUTHORITY\LocalService, as every MSI before S1d, made by msi-edit.ps1): the service then
       runs as its virtual account, the wait lines of both versions are in the log, the data stays,
       and so do the ports of the firewall rules, which the upgrade is not given.
    9. A second build of the same version (-RebuiltDir) over this MSI: it replaces this one (one
       Apps entry), every program file is there and the exes are the second build's; a config edit,
       the data and the HTTPS key stay; PORT on its command line wins over the remembered one.
    Each install also checks that exactly one Blue Onyx Prism is installed,
    the data folder's owner and DACL, the auth folder's protected DACL, the service's account
    (its virtual account NT SERVICE\BlueOnyxPrismService) and required privileges, that a process
    running as LocalService can neither read the HTTPS key nor open the service's process to read its
    memory, both firewall rules' program, port, scope and profiles, that the service runs on the Visual
    C++ runtime installed next to it, and the web UI: HTTPS answers behind a sign-in, the plain
    port sends browsers there, and `setup-code` prints the first account's code from the
    protected auth folder. Needs PowerShell 7 (-SkipCertificateCheck, -SkipHttpErrorCheck).
.PARAMETER Msi
    Path of the MSI to test.
.PARAMETER Port
    HTTP port the service listens on (default 32168).
.PARAMETER HttpsPort
    HTTPS port of the web UI, for its firewall rule (default 32169).
.PARAMETER Rounds
    The rounds to run, comma-separated, in order (default 1,2,3,4,5,6,7,8: round 9 needs a second
    MSI, which packaging.yml builds and release.yml does not). 1: refusals and the
    junction racer (ends with nothing installed and no data folder); 2: install, seed file; 3:
    plain uninstall (leaves the data folder); 4: over that folder, then a 0.2.0 folder and the
    manual step (leaves the data folder); 5: a token folder, then REMOVEDATA=1 (leaves nothing);
    6 and 7: a repair (/fa) each, from nothing to nothing: 6 with the service stopped first, 7
    with the service running, as a user would run it; 8: from nothing to nothing, a LocalService
    build, then this MSI over it; 9: from nothing to nothing, this MSI, then the one in -RebuiltDir
    over it. Rounds 2 to 5 need the state the round before left.
.PARAMETER RebuiltDir
    Round 9 only: a folder with exactly one .msi, a second build of -Msi's version, and the four
    exes it was built from, which must differ from the ones in -Msi.
#>
param(
    [Parameter(Mandatory)][string]$Msi,
    [int]$Port = 32168,
    [int]$HttpsPort = 32169,
    # Which rounds to run, in order ("1,2,3,4,5,6,7,8", the default, and 9; CI runs each as a step of its own).
    # Each round starts from the state the one before left on disk.
    [string]$Rounds = "1,2,3,4,5,6,7,8",
    [string]$RebuiltDir = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
# Invoke-Bounded, Show-Diagnostics: every program this test starts has a time limit, and a hang or
# a failed check prints the machine's state before the test fails. Enter-BopJob: killed past
# smoke-test-installers.sh's deadline, this test takes every process it started with it.
. (Join-Path $PSScriptRoot "bounded.ps1")
Enter-BopJob
# Invoke-AsNonAdmin, Start-JunctionRacer: what another local account could do, for the cases a
# data folder must be refused in and the race the install must not lose.
. (Join-Path $PSScriptRoot "junction-racer.ps1")
# New-BopLocalServiceBuild: round 8's older build, a copy of this MSI. Invoke-BopCom and
# Get-BopMsiColumn: what round 9 reads from its two MSIs.
. (Join-Path $PSScriptRoot "msi-edit.ps1")

# The HTTP status of a failed Invoke-WebRequest, 0 when there was none (refused, timed out,
# connection closed). Under StrictMode a missing .Response property would throw instead.
function Get-HttpCode($err) {
    $r = $err.Exception.PSObject.Properties["Response"]
    if ($r -and $r.Value) { return [int]$r.Value.StatusCode }
    return 0
}
$Msi = (Resolve-Path $Msi).Path
$Service = "BlueOnyxPrismService"
$DataDir = Join-Path $env:ProgramData "BlueOnyxPrism"
$Config = Join-Path $DataDir "blue_onyx_prism_config_service.json"
$TokenDir = Join-Path $DataDir "tools\hf"
$AuthDir = Join-Path $DataDir "auth"
# PORT and HTTPS_PORT name the firewall rules only, so the rounds that check what an upgrade, a
# repair and an uninstall make of them use ports the service does not listen on.
$OtherPort = $Port + 10000
$OtherHttpsPort = $HttpsPort + 10000
# Stands for what no download brings back (dataset frames, reviewed labels, training runs). In a
# folder of its own: nothing the service prunes walks it.
$SeedFile = Join-Path $DataDir "dataset\smoke-test\frame.labels.json"
$SeedText = "reviewed labels"
$InstallLog = Join-Path (Get-Location) "msi-install.log"
$UninstallLog = Join-Path (Get-Location) "msi-uninstall.log"

# The junction racers this test started (junction-racer.ps1): stopped on a failure too, so none
# keeps a core busy for the rest of the job.
# Held as Process objects with their handle open, never as bare ids: Windows reuses an id once the
# racer exited, and a Stop-Process on it could end any process, the runner's own included.
$Racers = [System.Collections.Generic.List[System.Diagnostics.Process]]::new()
function Stop-Racers {
    foreach ($p in $Racers) {
        try { if (-not $p.HasExited) { $p.Kill() } } catch { Write-Host "could not stop junction racer $($p.Id): $($_.Exception.Message)" }
    }
    $Racers.Clear()
}
# A marker of where the test is: a notice annotation (shown in the run's summary) with the time.
function Write-Phase([string]$Text) {
    Write-Host "::notice::smoke $(Get-Date -Format 'HH:mm:ss'): $Text"
}
function Fail([string]$Message, [string[]]$Logs = @()) {
    Write-Host "SMOKE TEST FAILED: $Message"
    Stop-Racers
    Show-Diagnostics -Logs $Logs -Service $Service -Ports @($Port, $HttpsPort) -DataDir $DataDir
    exit 1
}

# Every call passes /norestart: without it a silent msiexec that finds a file in use may restart the
# machine on its own, which ends the job with no log. A normal install or uninstall takes seconds;
# one still running after $MsiexecSeconds is a hang (Windows Installer busy with another
# installation, a custom action or a service that does not return): diagnostics, then it is
# killed and the test fails naming it, well before the step's timeout.
$MsiexecSeconds = 300
function Run-Msiexec([string]$What, [string[]]$MsiArgs, [string]$Log) {
    $r = Invoke-Bounded -What "msiexec $What" -File "msiexec.exe" -Arguments $MsiArgs -Seconds $MsiexecSeconds -Logs @($Log)
    if ($r.TimedOut) { Fail "msiexec $What did not finish within $MsiexecSeconds s (killed; its log and the machine's state are above)" @($Log) }
    return [int]$r.ExitCode
}

# 3010 is success with a restart held back: a file was in use. Say so, with the log.
function Note-RebootWanted([int]$Code, [string]$Log) {
    if ($Code -eq 3010) {
        Write-Host "msiexec exited with 3010: it wanted a restart, so a file was in use."
        Show-FileTail $Log
    }
}

$ProgDir = Join-Path ${env:ProgramFiles} "Blue Onyx Prism"
$TrayExe = Join-Path $ProgDir "blue-onyx-prism-tray.exe"
$RunKey = "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Run"
$StartMenu = Join-Path $env:ProgramData "Microsoft\Windows\Start Menu\Programs\Blue Onyx Prism"
$ProductKey = "HKLM:\SOFTWARE\BlueOnyxPrism"
$EventSourceKey = "HKLM:\SYSTEM\CurrentControlSet\Services\EventLog\Application\BlueOnyxPrism"

# Account names as icacls prints them (translated on a non-English Windows).
function Get-AccountName([string]$Sid) {
    return (New-Object System.Security.Principal.SecurityIdentifier($Sid)).Translate([System.Security.Principal.NTAccount]).Value
}
$Administrators = Get-AccountName "S-1-5-32-544"
$LocalSystem = Get-AccountName "S-1-5-18"
$LocalService = Get-AccountName "S-1-5-19"
$BuiltinUsers = Get-AccountName "S-1-5-32-545"

# The ACEs of $Path as icacls prints them: `<account>:(OI)(CI)(RX)`, the first one after the path.
function Get-Aces([string]$Path, [string[]]$Logs) {
    $r = Invoke-Bounded -What "icacls '$Path'" -File "icacls.exe" -Arguments @($Path) -Seconds 60 -Capture -Logs $Logs
    if ($r.TimedOut) { Fail "icacls '$Path' did not finish within 60 s (killed)" $Logs }
    $out = @($r.Output)
    if ($r.ExitCode -ne 0) { Fail "icacls '$Path' exited with $($r.ExitCode)`: $($out + $r.Errors)" $Logs }
    Write-Host ($out -join "`n")
    $aces = @()
    foreach ($line in $out) {
        $text = "$line"
        if ($text.StartsWith($Path)) { $text = $text.Substring($Path.Length) }
        if ($text.Trim() -match '^(.+?):((?:\([A-Za-z,]+\))+)$') {
            $aces += [pscustomobject]@{ Account = $Matches[1]; Rights = $Matches[2] }
        }
    }
    if ($aces.Count -eq 0) { Fail "no ACE could be read from icacls '$Path': $out" $Logs }
    return $aces
}

# Every right in a `(OI)(CI)(RX)` string that lets an account change something. An allow-list of
# what does not: inheritance flags, read, execute, list, read attributes, synchronize.
function Get-WriteRights([string]$Rights) {
    $harmless = "OI", "CI", "IO", "NP", "I", "RX", "R", "GR", "GE", "RD", "REA", "RA", "RC", "X", "S"
    return @($Rights -split '[(),]' | Where-Object { $_ -and $harmless -notcontains $_ })
}

function Assert-NoUserWrite([string]$Path, [string[]]$Logs) {
    foreach ($ace in @(Get-Aces $Path $Logs | Where-Object { $_.Account -eq $BuiltinUsers })) {
        $write = @(Get-WriteRights $ace.Rights)
        if ($write.Count -gt 0) { Fail "$BuiltinUsers can write to $Path`: $($ace.Rights)" $Logs }
    }
}

# NT SERVICE\BlueOnyxPrismService, the service's own SID (sc sidtype unrestricted, S1c M2) and,
# from S1d, the account it runs as (its virtual account).
$ServiceSid = "S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847"
$VirtualAccount = "NT SERVICE\$Service"
$LocalServiceAccount = "NT AUTHORITY\LocalService"

# The DACL of $Path, one "<SID> 0x<mask> <flags>" line per ACE (flags: OI, CI, NP, IO joined by
# ','; '-' for none), read with Get-Acl by SID and access mask: icacls prints the service's split
# modify differently by Windows version. Fails on an inherited or deny ACE or an unprotected DACL.
function Get-DaclLines([string]$Path, [string[]]$Logs) {
    $acl = Get-Acl -LiteralPath $Path
    if (-not $acl.AreAccessRulesProtected) { Fail "$Path has a DACL that is not protected" $Logs }
    $lines = @()
    foreach ($r in @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))) {
        $mask = [int64]([int]$r.FileSystemRights) -band 0xFFFFFFFFL
        $flags = @()
        if ($r.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ObjectInherit) { $flags += "OI" }
        if ($r.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ContainerInherit) { $flags += "CI" }
        if ($r.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::NoPropagateInherit) { $flags += "NP" }
        if ($r.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly) { $flags += "IO" }
        $line = "{0} 0x{1:x} {2}" -f $r.IdentityReference.Value, $mask, $(if ($flags) { $flags -join ',' } else { '-' })
        if ($r.IsInherited) { Fail "$Path has an inherited ACE: $line" $Logs }
        if ($r.AccessControlType -ne [System.Security.AccessControl.AccessControlType]::Allow) { Fail "$Path has a deny ACE: $line" $Logs }
        $lines += $line
    }
    return $lines
}

# Exactly the ACEs $Expected ("<SID> 0x<mask> <flags>", see Get-DaclLines), none inherited, the
# DACL protected. icacls' view is printed for the log.
function Assert-ExactDacl([string]$Path, [string[]]$Expected, [string[]]$Logs) {
    [void](Get-Aces $Path $Logs)
    $have = @(Get-DaclLines $Path $Logs | Sort-Object)
    $want = @($Expected | Sort-Object)
    if (($have -join "`n") -cne ($want -join "`n")) {
        Fail "$Path has the DACL`n  $($have -join "`n  ")`nexpected`n  $($want -join "`n  ")" $Logs
    }
}

# The service's ACEs on a folder it writes (scripts\data_folder.ps1, Get-BopModifyAces): modify
# inside (inherit-only), the folder itself without DELETE, OWNER RIGHTS read-permissions only.
$ServiceModify = @("$ServiceSid 0x1301bf OI,CI,IO", "$ServiceSid 0x1201bf -", "S-1-3-4 0x20000 OI,CI")
$AdminsAndSystem = @("S-1-5-32-544 0x1f01ff OI,CI", "S-1-5-18 0x1f01ff OI,CI")

# The owner of $Path as a SID string (Get-Acl reads the item itself).
function Get-OwnerSid([string]$Path) {
    return (Get-Acl -LiteralPath $Path).GetOwner([System.Security.Principal.SecurityIdentifier]).Value
}

function Test-ReparsePoint([string]$Path) {
    return (([System.IO.File]::GetAttributes($Path) -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

# S1c M2: the service's token holds its own SID (sc sidtype unrestricted), and another
# LocalService process can neither read the HTTPS key nor rewrite its DACL. $WantOwner: whom the
# service's process belongs to (Win32_Process.GetOwnerSid, what BopWaitServiceExit compares): from
# S1d the service's virtual account, its own SID; LocalService (S-1-5-19) for round 8's older build.
# CI measured (S1c, run 1) that a LocalService service's process is LocalService to GetOwnerSid
# and that everything it creates is owned by LocalService: without the OWNER RIGHTS entry every
# LocalService process would have the owner's READ_CONTROL and WRITE_DAC on the key (a key made
# by such a build stays owned by LocalService after the upgrade of round 8). Last, from a
# LocalService process, OpenProcess(PROCESS_VM_READ) on the service's process (S1d): denied once
# the service runs as its virtual account, so another service running as LocalService can no
# longer read its memory (the key, sessions); for the LocalService build it is reported only.
function Assert-ServiceSid([int]$ProcessId, [string]$Log, [string]$WantOwner = $ServiceSid) {
    $said = (& sc.exe qsidtype $Service | Out-String)
    if ($said -notmatch 'SERVICE_SID_TYPE\s*:\s*UNRESTRICTED') { Fail "the service's SID type is not unrestricted (sc qsidtype: $($said -replace '\s+', ' '))" @($Log) }
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcessId" -OperationTimeoutSec 30
    $owner = if ($proc) { (Invoke-CimMethod -InputObject $proc -MethodName GetOwnerSid -OperationTimeoutSec 30).Sid } else { "(no process)" }
    if ($owner -ne $WantOwner) { Fail "GetOwnerSid of the service process $ProcessId is $owner, expected $WantOwner (BopWaitServiceExit counts that account's processes)" @($Log) }
    Write-Host "Service SID type unrestricted; its process belongs to $owner."

    $key = Join-Path $AuthDir "tls\key.pem"
    $deadline = (Get-Date).AddSeconds(60)
    while (-not (Test-Path -LiteralPath $key) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
    if (-not (Test-Path -LiteralPath $key)) { Fail "$key was not created within 60 s of the service being ready" @($Log) }
    $keyOwner = Get-OwnerSid $key
    Write-Host "$key is owned by ${keyOwner}: $((Get-Acl -LiteralPath $key).Sddl)"

    # Controls, so each answer on the key means something: readable.txt (LocalService may modify
    # it, Administrators own it) must read and must refuse a DACL write; owned.txt (made by a
    # LocalService process, its DACL then naming nobody but Administrators) must refuse a read and
    # take a DACL write through owner rights alone. What keeps the probe off the key is then the
    # key's DACL and its OWNER RIGHTS entry. (CI, S1c: a FileStream opened for ChangePermissions
    # was refused on owned.txt too, it asks for more than WRITE_DAC; and a DACL written back
    # unchanged is never written, so readable.txt passed.)
    $probe = Join-Path $env:SystemDrive "bop-ls-probe-$Rand-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
    New-Item -ItemType Directory -Path $probe | Out-Null
    Invoke-Icacls-Checked $probe @("/inheritance:r", "/grant:r", "*S-1-5-32-544:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-19:(OI)(CI)M", "/Q") $Log
    $control = Join-Path $probe "owned.txt"
    $made = Invoke-AsLocalService $probe "[System.IO.File]::WriteAllText('$control', 'x')" $Log
    if (-not (Test-Path -LiteralPath $control)) { Fail "the LocalService probe could not make $control ($made)" @($Log) }
    if ((Get-OwnerSid $control) -ne "S-1-5-19") { Fail "$control is owned by $(Get-OwnerSid $control), not LocalService: the control tests nothing" @($Log) }
    Invoke-Icacls-Checked $control @("/inheritance:r", "/grant:r", "*S-1-5-32-544:F", "/Q") $Log
    $readable = Join-Path $probe "readable.txt"
    Set-Content -LiteralPath $readable -Value "r"

    # Each check: 'yes', 'denied' (access denied only), or 'error:<type>': a missing file or a
    # sharing violation must not pass for a refusal. read: ReadAllBytes. write_dac: the file's own
    # DACL read and written back, marked changed through its SDDL so .NET really writes it
    # (SetNamedSecurityInfo, WRITE_DAC; the same entries when allowed).
    $check = @'
function Try-It([scriptblock]$Do) {
    try {
        & $Do | Out-Null
        return 'yes'
    } catch {
        $e = $_.Exception
        while ($e.InnerException) { $e = $e.InnerException }
        if ($e -is [System.UnauthorizedAccessException]) { return 'denied' }
        return "error:$($e.GetType().Name)"
    }
}
function Try-Read([string]$Path) { Try-It { [System.IO.File]::ReadAllBytes($Path) } }
function Try-WriteDac([string]$Path) {
    Try-It {
        $access = [System.Security.AccessControl.AccessControlSections]::Access
        $sec = [System.IO.File]::GetAccessControl($Path, $access)
        $sec.SetSecurityDescriptorSddlForm($sec.GetSecurityDescriptorSddlForm($access), $access)
        [System.IO.File]::SetAccessControl($Path, $sec)
    }
}
'@
    foreach ($p in @($readable, $control, $key)) {
        $check += "`n`$out += '$p read=' + (Try-Read '$p') + ' write_dac=' + (Try-WriteDac '$p')"
    }
    $said = Invoke-AsLocalService $probe ("`$out = @()`n" + $check + "`n`$out -join ';'") $Log
    Write-Host "LocalService probe: $said"
    if ($said -notmatch [regex]::Escape("$readable read=yes write_dac=denied")) { Fail "the control failed: a LocalService process could not read $readable, or could rewrite its DACL without the right ($said); the probe shows nothing" @($Log) }
    if ($said -notmatch [regex]::Escape("$control read=denied write_dac=yes")) { Fail "the control failed: a LocalService process could not rewrite the DACL of a file it owns ($said); the probe shows nothing" @($Log) }
    if ($said -notmatch [regex]::Escape("$key read=denied write_dac=denied")) { Fail "another LocalService process can read $key or rewrite its DACL ($said)" @($Log) }
    Write-Host "Another LocalService process can neither read the HTTPS key nor change its permissions."

    # The control: the probe opens its own process (allowed), so a refusal means something.
    $vm = Invoke-AsLocalService $probe ($VmReadProbe + "`n'own=' + [BopVmRead]::Try(`$PID) + ' service=' + [BopVmRead]::Try($ProcessId)") $Log
    Write-Host "LocalService probe, OpenProcess(PROCESS_VM_READ): $vm"
    if ($vm -notmatch 'own=yes') { Fail "the control failed: a LocalService process could not open itself for PROCESS_VM_READ ($vm); the probe shows nothing" @($Log) }
    if ($WantOwner -eq $ServiceSid) {
        if ($vm -notmatch 'service=denied') { Fail "a LocalService process can open the service's process $ProcessId for PROCESS_VM_READ ($vm), or the probe failed: the service must run as its virtual account" @($Log) }
        Write-Host "::notice::A LocalService process cannot open the service's process for PROCESS_VM_READ ($vm)."
    } else {
        Write-Host "::notice::A LocalService process against the service of the LocalService build: $vm (the reason the service runs as its virtual account from S1d on)."
    }
    Remove-Item -LiteralPath $probe -Recurse -Force
}

# What Invoke-AsLocalService runs for the PROCESS_VM_READ probe (C# 5, Windows PowerShell): 'yes',
# 'denied' (access denied only) or 'error:<code>'.
$VmReadProbe = @'
Add-Type -TypeDefinition 'using System; using System.Runtime.InteropServices; public static class BopVmRead { [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr OpenProcess(uint access, bool inherit, int pid); [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h); public static string Try(int pid) { IntPtr h = OpenProcess(0x0010, false, pid); if (h == IntPtr.Zero) { int e = Marshal.GetLastWin32Error(); return e == 5 ? "denied" : "error:" + e; } CloseHandle(h); return "yes"; } }'
'@

function Invoke-Icacls-Checked([string]$Path, [string[]]$Arguments, [string]$Log) {
    $r = Invoke-Bounded -What "icacls '$Path'" -File "icacls.exe" -Arguments (@($Path) + $Arguments) -Seconds 60 -Capture -Logs @($Log)
    if ($r.TimedOut -or $r.ExitCode -ne 0) { Fail "icacls '$Path' $($Arguments -join ' ') failed: $($r.Output + $r.Errors)" @($Log) }
}

# Runs $Code in powershell.exe as NT AUTHORITY\LocalService (a scheduled task: no service SID,
# what any other service running as LocalService has) and returns what it wrote to stdout. The
# script and its output live in $Dir, which LocalService may write.
function Invoke-AsLocalService([string]$Dir, [string]$Code, [string]$Log) {
    $n = [guid]::NewGuid().ToString("N").Substring(0, 8)
    $script = Join-Path $Dir "probe-$n.ps1"
    $out = Join-Path $Dir "probe-$n.txt"
    Set-Content -LiteralPath $script -Value "& { $Code } *> '$out'" -Encoding UTF8
    $ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    $name = "bop-ls-probe-$Rand-$n"
    $action = New-ScheduledTaskAction -Execute $ps -Argument "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$script`""
    $principal = New-ScheduledTaskPrincipal -UserId "NT AUTHORITY\LOCALSERVICE" -LogonType ServiceAccount
    Register-ScheduledTask -TaskName $name -Action $action -Principal $principal | Out-Null
    try {
        Start-ScheduledTask -TaskName $name
        $deadline = (Get-Date).AddSeconds(90)
        do {
            Start-Sleep -Milliseconds 500
            $task = Get-ScheduledTask -TaskName $name
        } while (($task.State -eq "Running" -or -not (Test-Path -LiteralPath $out)) -and (Get-Date) -lt $deadline)
        if ($task.State -eq "Running" -or -not (Test-Path -LiteralPath $out)) { Fail "the LocalService probe task $name did not finish within 90 s (state $($task.State))" @($Log) }
        $info = Get-ScheduledTaskInfo -TaskName $name
        $text = (Get-Content -LiteralPath $out -Raw)
        if ($null -eq $text) { $text = "" }
        return "$($text.Trim()) (task result $($info.LastTaskResult))"
    } finally {
        Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
    }
}

# The junction racer (junction-racer.ps1), started by rounds 1 and 5.
# Waits until the racer started ($Racer.Ready says admin=False), else fails.
function Wait-RacerReady($Racer) {
    $deadline = (Get-Date).AddSeconds(90)
    while (-not (Test-Path -LiteralPath $Racer.Ready) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    if (-not (Test-Path -LiteralPath $Racer.Ready)) { Fail "the junction racer (pid $($Racer.Id)) did not start within 90 s" }
    $ready = (Get-Content -LiteralPath $Racer.Ready -Raw).Trim()
    if ($ready -ne "admin=False") {
        $log = if (Test-Path -LiteralPath $Racer.Log) { Get-Content -LiteralPath $Racer.Log -Raw } else { "" }
        Fail "the junction racer is not a non-admin or failed to start ('$ready' $log)"
    }
}

# Stops the racer (if still running) and returns its result line.
function Stop-Racer($Racer) {
    Set-Content -LiteralPath $Racer.Stop -Value "stop"
    $deadline = (Get-Date).AddSeconds(60)
    while (-not (Test-Path -LiteralPath $Racer.Log) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    if (-not (Test-Path -LiteralPath $Racer.Log)) { Fail "the junction racer (pid $($Racer.Id)) wrote no result within 60 s of being stopped" }
    Start-Sleep -Milliseconds 500
    if (-not $Racer.Process.WaitForExit(30000)) { Fail "the junction racer (pid $($Racer.Id)) still runs 30 s after writing its result" }
    [void]$Racers.Remove($Racer.Process)
    return (Get-Content -LiteralPath $Racer.Log -Raw).Trim()
}

# ---- The REMOVEDATA=1 delete raced by an account with fewer rights (round 5) ------------------
# The MSI deletes the data folder as SYSTEM with blue-onyx-prism-service.exe --remove-data-folder,
# and the service's account may change anything in that folder. Here a test folder gives the
# racer (junction-racer.ps1 -Flip: Administrators deny-only, the stand-in for that account)
# Modify, a canary beside it only Administrators and SYSTEM may change, and this elevated test
# runs the delete. The racer turns 50 empty folders in it into mount points to the canary and
# back, over and over. rd /s /q, the MSI's delete before, must be caught at least once (the
# canary's files deleted through a mount point, which the racer itself could never do), or the
# race proves nothing; the installed exe must never be, on 5 runs with the racer turning folders.
function Assert-DeleteRace([string]$Log) {
    $exe = Join-Path $ProgDir "blue-onyx-prism-service.exe"
    $base = Join-Path $env:SystemDrive "bop-delete-race-$Rand"
    $work = Join-Path ([System.IO.Path]::GetTempPath()) "bop-delete-racer-$Rand"
    $canary = Join-Path $base "canary"
    New-Item -ItemType Directory -Force -Path (Join-Path $canary "sub") | Out-Null
    & icacls.exe $base /inheritance:r /grant:r "*S-1-5-32-544:(OI)(CI)F" "*S-1-5-18:(OI)(CI)F" /Q | Out-Null
    if ($LASTEXITCODE -ne 0) { Fail "icacls could not protect $base" @($Log) }
    $keep = @((Join-Path $canary "keep.txt"), (Join-Path $canary "sub\keep.txt"))
    # rd deletes the canary's subfolder too when it follows a mount point: made again here.
    function Reset-Canary {
        New-Item -ItemType Directory -Force -Path (Join-Path $canary "sub") | Out-Null
        foreach ($f in $keep) { Set-Content -LiteralPath $f -Value "keep" }
    }
    function Test-CanaryWhole { return -not @($keep | Where-Object { -not (Test-Path -LiteralPath $_) }) }
    $script:DeleteRaceRuns = 0
    # One race: a fresh root the racer may change (a\ with 500 files, v000..v049 empty), the
    # racer, the delete; the racer's result and the delete's output.
    function Invoke-Race([scriptblock]$Delete) {
        $script:DeleteRaceRuns++
        $root = Join-Path $base "run-$script:DeleteRaceRuns"
        $a = Join-Path $root "a"
        New-Item -ItemType Directory -Path $a | Out-Null
        & icacls.exe $root /grant "*S-1-5-32-545:(OI)(CI)M" /Q | Out-Null
        for ($i = 0; $i -lt 500; $i++) { [System.IO.File]::WriteAllText((Join-Path $a ('{0:D5}.txt' -f $i)), "data") }
        for ($i = 0; $i -lt 50; $i++) { New-Item -ItemType Directory -Path (Join-Path $root ('v{0:D3}' -f $i)) | Out-Null }
        $racer = Start-JunctionRacer -Path $root -Target $canary -Work (Join-Path $work "run-$script:DeleteRaceRuns") -Seconds 120 -Flip
        $Racers.Add($racer.Process)
        Wait-RacerReady $racer
        $out = (& $Delete $root) -join " "
        $result = Stop-Racer $racer
        if ($result -notmatch '^flipped (\d+) of 50 admin=False$' -or [int64]$Matches[1] -lt 1) { Fail "the junction racer's result is '$result', expected folders turned by a non-admin" @($Log) }
        return [pscustomobject]@{ Root = $root; Racer = $result; Out = $out }
    }

    Reset-Canary
    # How often rd is caught depends on the machine: mostly at try 1 or 2, on some not in 10 tries. So
    # the control has a time limit instead of a number of tries (about 2 s each).
    $caught = $false
    $deadline = (Get-Date).AddMinutes(5)
    for ($try = 1; -not $caught -and (Get-Date) -lt $deadline; $try++) {
        $r = Invoke-Race { param($root) & cmd.exe /d /c rd /s /q "$root" 2>&1 }
        $caught = -not (Test-CanaryWhole)
        Write-Host "rd /s /q raced ($try): racer $($r.Racer), canary whole $(-not $caught)"
    }
    if (-not $caught) { Fail "rd /s /q was never caught following a mount point the racer made, in $($try - 1) tries: the race proves nothing about the MSI's delete" @($Log) }
    Reset-Canary

    for ($try = 1; $try -le 5; $try++) {
        $r = Invoke-Race { param($root) & $exe --remove-data-folder "$root"; "exit $LASTEXITCODE" }
        Write-Host "blue-onyx-prism-service.exe --remove-data-folder raced ($try): racer $($r.Racer), canary whole $(Test-CanaryWhole); $($r.Out)"
        if (-not (Test-CanaryWhole)) { Fail "blue-onyx-prism-service.exe --remove-data-folder followed a mount point the racer made and deleted the canary's files ($($r.Out))" @($Log) }
        if ($r.Out -notmatch "never followed\. exit 0$" -or (Test-Path -LiteralPath $r.Root)) { Fail "blue-onyx-prism-service.exe --remove-data-folder left $($r.Root) ($($r.Out))" @($Log) }
    }
    # What rd's runs left (their folders went, but nothing below needs rd now).
    & $exe --remove-data-folder "$base" | Out-Null
    & $exe --remove-data-folder "$work" | Out-Null
    Write-Host "The REMOVEDATA=1 delete never followed a mount point a non-admin made during it (5 runs); rd /s /q did."
}

# The REMOVEDATA=1 uninstall's log holds the exe's line: the data folder went through
# blue-onyx-prism-service.exe --remove-data-folder, not some other delete. The wait for the
# service's process (BopWaitServiceExitOnRemove) ran before it, so no process of the service still
# held a file in the folder.
function Assert-RemoveLine([string]$Log) {
    $line = Select-String -LiteralPath $Log -Pattern "Blue Onyx Prism data folder: deleted .*, links in it deleted as links, never followed" | Select-Object -First 1
    if (-not $line) { Fail "the uninstall log has no 'deleted ..., links in it deleted as links, never followed' line from blue-onyx-prism-service.exe --remove-data-folder" @($Log) }
    $wait = Select-String -LiteralPath $Log -Pattern 'Blue Onyx Prism stop wait: \d+ process' | Select-Object -First 1
    if (-not $wait -or $wait.LineNumber -ge $line.LineNumber) { Fail "the uninstall log has no 'Blue Onyx Prism stop wait:' line before the data folder's delete (line $($line.LineNumber))" @($Log) }
    Write-Host "::notice::round 5 $($line.Line.Trim())"
}

# Checked here with icacls and Get-Acl, not with scripts\data_folder.ps1: a mistake in that
# script's own reading of a descriptor must not pass both.
# $RulePorts: the HTTP and the HTTPS port the firewall rules are for.
function Assert-Hardening([string]$Log, [int[]]$RulePorts = @($Port, $HttpsPort)) {
    if (Test-ReparsePoint $DataDir) { Fail "$DataDir is a reparse point (junction or link)" @($Log) }
    $owner = Get-OwnerSid $DataDir
    if ($owner -ne "S-1-5-32-544" -and $owner -ne "S-1-5-18") { Fail "$DataDir is owned by $owner, expected Administrators or SYSTEM" @($Log) }
    # Users: read the folder and the files directly in it (the tray reads the port from the
    # config), nothing below: (OI)(NP) reaches files in the folder and no subfolder.
    Assert-ExactDacl $DataDir ($AdminsAndSystem + $ServiceModify + @("S-1-5-32-545 0x1200a9 OI,NP")) @($Log)
    # The service writes the config anew (write_atomic). CI showed its entries as explicit copies of
    # the folder's (no (I)), so either form passes: Users read it and nothing more, on an upgrade too.
    Assert-NoUserWrite $Config @($Log)
    $userRead = @(Get-Aces $Config @($Log) | Where-Object { $_.Account -eq $BuiltinUsers -and $_.Rights -match '^(\(I\))?\(RX\)$' })
    if ($userRead.Count -ne 1) { Fail "$Config does not let Users read it ((RX)): the tray could not read the port" @($Log) }
    foreach ($sub in @(Get-ChildItem -LiteralPath $DataDir -Directory -Force)) {
        if (@(Get-Aces $sub.FullName @($Log) | Where-Object { $_.Account -eq $BuiltinUsers }).Count -gt 0) {
            Fail "$($sub.FullName) has an entry for $BuiltinUsers (only the data folder and its files may)" @($Log)
        }
    }
    Write-Host "Data folder: a real folder owned by $owner, DACL protected; Users read it and its files only."

    $svcKey = Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Services\$Service"
    if (-not $svcKey.PSObject.Properties["RequiredPrivileges"]) { Fail "the service has no RequiredPrivileges value" @($Log) }
    $privileges = @($svcKey.RequiredPrivileges)
    if ($privileges.Count -ne 1 -or $privileges[0] -ne "SeChangeNotifyPrivilege") {
        Fail "required privileges are '$($privileges -join ', ')', expected only SeChangeNotifyPrivilege" @($Log)
    }
    Write-Host "Required privileges: $($privileges -join ', ')."
    # `sc failureflag 1`: recovery also when the service stops itself with an error code (a start
    # that gave up on a busy port), not only on a crash.
    if (-not $svcKey.PSObject.Properties["FailureActionsOnNonCrashFailures"] -or $svcKey.FailureActionsOnNonCrashFailures -ne 1) {
        Fail "the service's failure actions do not apply to non-crash failures (sc failureflag)" @($Log)
    }
    Write-Host "Failure actions apply to non-crash failures."
    # --set-preshutdown-timeout (MSI custom action): an OS shutdown waits for the service's bounded
    # stop (runner::SERVICE_MANAGER_STOP, 75 s) instead of Windows' default 10 s.
    if (-not $svcKey.PSObject.Properties["PreshutdownTimeout"] -or $svcKey.PreshutdownTimeout -ne 75000) {
        Fail "the service's preshutdown timeout is not 75000 ms (blue-onyx-prism-service.exe --set-preshutdown-timeout)" @($Log)
    }
    Write-Host "Preshutdown timeout: $($svcKey.PreshutdownTimeout) ms."

    # The HTTP port (Blue Iris) and the HTTPS port (web UI): for the service's exe only, the same
    # scope and profiles.
    $problem = Get-BopFirewallProblem $RulePorts[0] $RulePorts[1] (Join-Path $ProgDir "blue-onyx-prism-service.exe")
    if ($problem) { Fail $problem @($Log) }
    foreach ($name in @("Blue Onyx Prism ($($RulePorts[0]))", "Blue Onyx Prism HTTPS ($($RulePorts[1]))")) {
        $rules = @(Get-NetFirewallRule -DisplayName $name)
        if ($rules.Count -ne 1) { Fail "$($rules.Count) firewall rules named '$name', expected 1" @($Log) }
        $scope = @(($rules[0] | Get-NetFirewallAddressFilter).RemoteAddress)
        $outside = @($scope | Where-Object { $_ -notlike "LocalSubnet*" })
        if ($scope.Count -eq 0 -or $outside.Count -gt 0) { Fail "firewall rule '$name' remote addresses are '$($scope -join ', ')', expected LocalSubnet" @($Log) }
        $fwProfiles = "$($rules[0].Profile)"
        if ($fwProfiles -ne "Domain, Private") { Fail "firewall rule '$name' profiles are '$fwProfiles', expected 'Domain, Private'" @($Log) }
        Write-Host "Firewall rule '$name': the service's exe, $($scope -join ', '), $fwProfiles."
    }

    # <data root>\auth (HTTPS key): its own protected DACL, nothing for Users.
    if (-not (Test-Path $AuthDir)) { Fail "$AuthDir was not created" @($Log) }
    Assert-ExactDacl $AuthDir ($AdminsAndSystem + $ServiceModify) @($Log)
    $authSids = @((Get-Acl -LiteralPath $AuthDir).Access | ForEach-Object {
        $_.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value })
    if ($authSids -contains "S-1-5-32-545") { Fail "$AuthDir has an entry for Users (S-1-5-32-545)" @($Log) }
    Write-Host "Auth folder DACL is protected; Users have no access."
}

# What an older version left: the data folder inherits from ProgramData, Users can write, and a
# saved token sits in a folder with no ACL of its own.
function Set-OlderVersionData {
    $r = Invoke-Bounded -What "icacls '$DataDir' (older ACL)" -File "icacls.exe" -Arguments @($DataDir, "/inheritance:e", "/grant", "*S-1-5-32-545:(OI)(CI)M", "/Q") -Seconds 60 -Capture
    if ($r.TimedOut) { Fail "icacls '$DataDir' did not finish within 60 s (killed)" }
    if ($r.ExitCode -ne 0) { Fail "icacls '$DataDir' exited with $($r.ExitCode)`: $($r.Output + $r.Errors)" }
    New-Item -ItemType Directory -Force -Path $TokenDir | Out-Null
    Set-Content -Path (Join-Path $TokenDir "token") -Value "not-a-real-token"
}

function Assert-TokenFolderProtected([string]$Log) {
    Assert-ExactDacl $TokenDir ($AdminsAndSystem + @("$ServiceSid 0x1200a9 OI,CI")) @($Log)
    $token = Join-Path $TokenDir "token"
    if (@(Get-Aces $token @($Log) | Where-Object { $_.Account -eq $BuiltinUsers }).Count -gt 0) {
        Fail "$BuiltinUsers can read $token" @($Log)
    }
    Write-Host "Token folder DACL is protected; Users have no access."
}

# The Visual C++ runtime ships next to the exes (stage-vcruntime.ps1), and the running service
# took those copies, not System32's: Windows looks in the program folder first, for the OpenVINO
# and ONNX Runtime DLLs the service loaded from the data folder too. Ready (200) means those
# loaded and serve, so this checks them against the shipped runtime.
$VcRuntimeDlls = "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"
function Assert-VcRuntime([int]$ProcessId, [string]$Log) {
    foreach ($name in $VcRuntimeDlls) {
        $path = Join-Path $ProgDir $name
        if (-not (Test-Path $path)) { Fail "$path missing after install" @($Log) }
        $v = (Get-Item $path).VersionInfo
        Write-Host "Installed $name $($v.FileVersion)"
    }
    try {
        $modules = @((Get-Process -Id $ProcessId -ErrorAction Stop).Modules)
    } catch {
        Fail "cannot list the modules of the service process $ProcessId`: $($_.Exception.Message)" @($Log)
    }
    # The exe links vcruntime140 itself, so it must be loaded, from the program folder. msvcp140 is
    # loaded only when a C++ runtime DLL links it dynamically (first CI run: the runtime that
    # served did not); when it is loaded it must be the shipped copy too.
    foreach ($name in "vcruntime140.dll", "msvcp140.dll") {
        $loaded = @($modules | Where-Object { $_.ModuleName -ieq $name })
        if ($loaded.Count -eq 0) {
            if ($name -ieq "vcruntime140.dll") {
                Fail "the service has no vcruntime140.dll loaded: the exe no longer links the runtime dynamically, or the module list is incomplete" @($Log)
            }
            Write-Host "$name is not loaded in the service process (no loaded DLL links it dynamically)."
            continue
        }
        foreach ($m in $loaded) {
            if ((Split-Path -Parent $m.FileName) -ine $ProgDir) {
                Fail "the service loaded $($m.FileName), not the copy in $ProgDir" @($Log)
            }
        }
    }
    $runtimes = @($modules | Where-Object { $_.ModuleName -match '^(openvino|onnxruntime|tbb)' } | ForEach-Object { $_.FileName })
    $crt = @($modules | Where-Object { $_.ModuleName -match '^(vcruntime|msvcp|ucrtbase)' } | ForEach-Object { $_.FileName })
    Write-Host "Service uses the shipped VC++ runtime. Runtime DLLs loaded: $($runtimes -join ', '). C runtime DLLs: $($crt -join ', ')"
}

# The status and the resolved Location of a browser GET of $Url, redirects not followed and the
# certificate not checked (the service's own self-signed one).
function Get-Redirect([string]$Url) {
    $out = & curl.exe -s -k -o NUL -H "Accept: text/html" --connect-timeout 5 --max-time 10 -w '%{http_code} %{redirect_url}' $Url
    $parts = "$out".Split(' ', 2)
    [pscustomobject]@{ Code = [int]$parts[0]; Location = $(if ($parts.Count -gt 1) { $parts[1].Trim() } else { "" }) }
}

# The web UI: HTTPS behind a sign-in (the service's own self-signed certificate, so no
# certificate check here), the plain port sending browsers there (308), and the first account's
# one-time setup code, which the service made in the auth folder and `setup-code` prints. The code
# itself is never written to the job's log.
function Assert-WebUi([string]$Log) {
    $tls = "https://127.0.0.1:$HttpsPort"
    $html = @{ Accept = "text/html" }
    $deadline = (Get-Date).AddSeconds(60)
    $code = 0
    while ((Get-Date) -lt $deadline) {
        try {
            # The sign-in page, or the setup page it sends to before the first account.
            $code = [int](Invoke-WebRequest -Uri "$tls/login" -Headers $html -SkipCertificateCheck -UseBasicParsing -TimeoutSec 10).StatusCode
        } catch {
            $code = Get-HttpCode $_
        }
        if ($code -eq 200) { break }
        Start-Sleep -Seconds 2
    }
    if ($code -ne 200) { Fail "$tls/login did not answer 200 within 60 s (last: $code)" @($Log) }
    Write-Host "GET $tls/login -> 200"
    # curl.exe, not Invoke-WebRequest: with -MaximumRedirection 0, PowerShell 7 throws on a
    # redirect even with -SkipHttpErrorCheck. curl does not follow one and reports the status and
    # the resolved Location.
    $r = Get-Redirect "$tls/config"
    # The sign-in page, or the setup page while no account exists (a fresh install).
    if ($r.Code -ne 303 -or -not ($r.Location.StartsWith("$tls/login") -or $r.Location -eq "$tls/setup")) {
        Fail "$tls/config without a sign-in answered $($r.Code) to '$($r.Location)', expected 303 to the login or setup page" @($Log)
    }
    Write-Host "GET $tls/config without a sign-in -> 303 $($r.Location)"
    $plain = "http://127.0.0.1:$Port/config"
    $r = Get-Redirect $plain
    if ($r.Code -ne 308 -or $r.Location -ne "$tls/config") {
        Fail "$plain answered $($r.Code) to '$($r.Location)', expected 308 to $tls/config" @($Log)
    }
    Write-Host "GET $plain -> 308 $($r.Location)"

    $codeFile = Join-Path $AuthDir "setup-code"
    if (-not (Test-Path -LiteralPath $codeFile)) { Fail "$codeFile missing: the service made no setup code" @($Log) }
    $codeSids = @((Get-Acl -LiteralPath $codeFile).Access | ForEach-Object {
        $_.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value })
    if ($codeSids -contains "S-1-5-32-545") { Fail "$codeFile has an entry for Users (S-1-5-32-545)" @($Log) }
    $cli = Join-Path $ProgDir "blue-onyx-prism.exe"
    $r = Invoke-Bounded -What "blue-onyx-prism setup-code" -File $cli -Arguments @("--config", $Config, "setup-code") -Seconds 120 -Capture -Logs @($Log)
    if ($r.TimedOut) { Fail "setup-code did not finish within 120 s (killed)" @($Log) }
    if ($r.ExitCode -ne 0) { Fail "setup-code exited with $($r.ExitCode)`: $($r.Errors -join ' ')" @($Log) }
    $out = @($r.Output)
    if (-not (($out -join "`n") -match '(?m)^Setup code: [A-Z2-7-]{20,}')) { Fail "setup-code printed no setup code" @($Log) }
    Write-Host "setup-code prints a code; $codeFile has no entry for Users."
}

# The Blue Onyx Prism entries of Settings, Apps: one per installed product.
function Get-AppsEntries {
    return @(Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*", "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*" -ErrorAction SilentlyContinue |
        Where-Object { $_.PSObject.Properties["DisplayName"] -and $_.DisplayName -like "Blue Onyx Prism*" })
}

# $Mode: /i (install) or /fa (repair: every file again, the custom actions again). $Package and
# $Account: round 8's LocalService build (msi-edit.ps1) and the account its service runs as, or
# round 9's second build. $PortArgs: the port properties on the command line (@(): none);
# $RulePorts: the two ports the firewall rules must be for afterwards.
function Install-AndCheck([string]$Log, [string]$Mode = "/i", [string[]]$Extra = @(), [string]$Package = $Msi, [string]$Account = $VirtualAccount,
    [string[]]$PortArgs = @("PORT=$Port", "HTTPS_PORT=$HttpsPort"), [int[]]$RulePorts = @($Port, $HttpsPort)) {
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Running msiexec $Mode $Package $(($PortArgs + $Extra) -join ' ') ..."
    $rc = Run-Msiexec $Mode (@($Mode, $Package, "/qn", "/norestart", "/l*v", $Log) + $PortArgs + $Extra) $Log
    if ($rc -ne 0 -and $rc -ne 3010) { Fail "msiexec $Mode exited with $rc $(Get-MsiexecMeaning $rc)" @($Log) }
    Note-RebootWanted $rc $Log
    # Before every other check: a package installed beside the one already there can also break what
    # the checks below look at (two firewall rules of one name, say), without them naming the cause.
    $apps = @(Get-AppsEntries)
    if ($apps.Count -ne 1) {
        $names = @($apps | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion) $($_.PSChildName)" }) -join ", "
        Fail "$($apps.Count) Blue Onyx Prism products installed after msiexec $Mode ($names), expected 1" @($Log)
    }
    if (-not (Select-String -LiteralPath $Log -SimpleMatch "Blue Onyx Prism data folder: " -Quiet)) {
        Fail "the log has no line from scripts\data_folder.ps1 (did the BopDataFolder action run?)" @($Log)
    }
    # An entry data_folder.ps1 could not reset (Reset-BopLocalServiceBelow) is a WARNING line.
    $warned = @(Select-String -LiteralPath $Log -SimpleMatch "Blue Onyx Prism data folder WARNING:")
    if ($warned.Count -gt 0) { Fail "data_folder.ps1 warned: $($warned[0].Line.Trim())" @($Log) }

    # sc.exe runs through WixQuietExec, without a console: its answers are in the log, without their
    # "[SC]", which Windows Installer takes for the name of a property and drops.
    if (-not (Select-String -LiteralPath $Log -SimpleMatch "ChangeServiceConfig2 SUCCESS" -Quiet)) {
        Fail "the log has no output of sc.exe (did its actions run through WixQuietExec?)" @($Log)
    }

    $svc = Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30
    if (-not $svc) { Fail "service $Service does not exist after install" @($Log) }
    if ($svc.StartName -ne $Account) { Fail "service runs as '$($svc.StartName)', expected $Account" @($Log) }
    Write-Host "Service registered: $($svc.PathName) as $($svc.StartName)"

    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Service $Service).Status -ne "Running" -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
    if ((Get-Service $Service).Status -ne "Running") { Fail "service is $((Get-Service $Service).Status), expected Running within 60 s" @($Log) }
    Write-Host "Service is Running."
    $pidRunning = (Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30).ProcessId

    # /v1/status answers 200 (ready) or 503 (models still initializing/downloading); only the listener matters.
    $url = "http://127.0.0.1:$Port/v1/status"
    $deadline = (Get-Date).AddSeconds(120)
    $code = 0
    while ((Get-Date) -lt $deadline) {
        try {
            $code = [int](Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5).StatusCode
        } catch {
            $code = Get-HttpCode $_
        }
        if ($code -eq 200 -or $code -eq 503) { break }
        Start-Sleep -Seconds 2
    }
    if ($code -ne 200 -and $code -ne 503) { Fail "$url did not answer 200/503 within 120 s (last: $code)" @($Log) }
    Write-Host "GET $url -> $code"

    # Ready (200) means the downloaded runtime loads and the model serves; answering alone could
    # hide a service that fails and is restarted by its failure actions.
    $deadline = (Get-Date).AddSeconds(360)
    while ($code -ne 200 -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        try {
            $code = [int](Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 5).StatusCode
        } catch {
            $code = Get-HttpCode $_
        }
    }
    if ($code -ne 200) { Fail "$url not ready (200) within 6 min (last: $code)" @($Log) }
    $pidNow = (Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30).ProcessId
    if ($pidNow -ne $pidRunning) { Fail "the service process changed ($pidRunning -> $pidNow): it was restarted" @($Log) }
    Write-Host "Service ready, same process."
    Assert-VcRuntime $pidNow $Log

    if (-not (Test-Path $Config)) { Fail "$Config was not created" @($Log) }
    Write-Host "Config present: $Config"
    Assert-ServiceSid $pidNow $Log $(if ($Account -eq $VirtualAccount) { $ServiceSid } else { "S-1-5-19" })

    Assert-Hardening $Log $RulePorts
    Assert-WebUi $Log

    # Tray: exe, start-at-login Run value, Start Menu shortcut (the tray itself is not run: no desktop session in CI).
    if (-not (Test-Path $TrayExe)) { Fail "$TrayExe missing after install" @($Log) }
    $run = (Get-ItemProperty -Path $RunKey -Name BlueOnyxPrismTray -ErrorAction SilentlyContinue).BlueOnyxPrismTray
    if (-not $run) { Fail "Run value BlueOnyxPrismTray missing after install" @($Log) }
    if ($run -ne "`"$TrayExe`"") { Fail "Run value is '$run', expected '`"$TrayExe`"'" @($Log) }
    if (-not (Test-Path (Join-Path $StartMenu "Blue Onyx Prism.lnk"))) { Fail "Start Menu shortcut 'Blue Onyx Prism' missing" @($Log) }
    if (-not (Get-ChildItem -Path $StartMenu -Filter "Blue Onyx Prism Web UI*" -ErrorAction SilentlyContinue)) { Fail "Start Menu shortcut 'Blue Onyx Prism Web UI' missing" @($Log) }
    if (-not (Test-Path $ProductKey)) { Fail "$ProductKey missing after install" @($Log) }
    # The marker the next build's launch conditions read (main.wxs, BOP_RULE_MARKER).
    $rule = (Get-ItemProperty -Path $ProductKey -Name DataFolderRule -ErrorAction SilentlyContinue).DataFolderRule
    if ($rule -ne 1) { Fail "$ProductKey has no DataFolderRule = 1 after install (found '$rule')" @($Log) }
    # The ports the next upgrade, repair or uninstall takes the rules' names from.
    $key = Get-Item -LiteralPath $ProductKey
    $kept = "$($key.GetValue('Port')), $($key.GetValue('HttpsPort'))"
    if ($kept -ne ($RulePorts -join ', ')) { Fail "$ProductKey remembers the ports '$kept', expected '$($RulePorts -join ', ')'" @($Log) }
    Write-Host "Tray exe, Run value, Start Menu shortcuts and registry key present; ports $kept remembered."

    # What the console exe creates when run from the program folder (config, downloads): not
    # MSI files, so only the uninstall's folder cleanup removes them.
    New-Item -ItemType Directory -Force -Path (Join-Path $ProgDir "openvino") | Out-Null
    Set-Content -Path (Join-Path $ProgDir "openvino\placeholder.dll") -Value "x"
    Set-Content -Path (Join-Path $ProgDir "blue_onyx_prism_config.json") -Value "{}"
}

function Set-SeedFile {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $SeedFile) | Out-Null
    Set-Content -Path $SeedFile -Value $SeedText
}

function Assert-DataKept([string]$Log) {
    if (-not (Test-Path $Config)) { Fail "$Config was removed" @($Log) }
    if (-not (Test-Path $SeedFile)) { Fail "$SeedFile was removed" @($Log) }
    if ((Get-Content -Path $SeedFile -Raw).Trim() -cne $SeedText) { Fail "$SeedFile was changed" @($Log) }
    Write-Host "Data folder kept: config and the seeded dataset file are there."
}

# $Properties: what is passed to msiexec. Only REMOVEDATA=1 may delete the data folder. $Package:
# the MSI that is installed (round 9's second build; msiexec /x of another one finds no product).
# The uninstall waits for the service's process before it removes the files
# (BopWaitServiceExitOnRemove, main.wxs): its line must be in the log, and the process must have
# ended (at most 60 s later here; the next install would otherwise replace files under it). One
# notice says both.
function Uninstall-AndCheck([string]$Log, [string[]]$Properties = @(), [string]$Package = $Msi) {
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Uninstalling $Package ($($Properties -join ' ')) ..."
    $svcProc = Get-ServiceProcess $Service
    $rc = Run-Msiexec "/x $($Properties -join ' ')" (@("/x", $Package, "/qn", "/norestart", "/l*v", $Log) + $Properties) $Log
    $returned = Get-Date
    if ($rc -ne 0 -and $rc -ne 3010) { Fail "msiexec /x exited with $rc $(Get-MsiexecMeaning $rc)" @($Log) }
    Note-RebootWanted $rc $Log
    $end = Wait-ServiceProcessEnd $svcProc "msiexec /x" $returned
    if (-not $end.Ended) { Fail "$($end.Text) (an install now would replace files under it)" @($Log) }
    # The MSI's own wait: its line, and that it waited for the process seen before /x.
    $wait = Get-BopUninstallWait $Log $end
    if ($wait.Problem) { Fail "the uninstall: $($wait.Problem)" @($Log) }
    if ($wait.Line -match 'could not be listed') { Fail "the uninstall's wait could not list the processes of the service's SID: $($wait.Line)" @($Log) }
    Write-Host "::notice::$(Split-Path -Leaf $Log): $($wait.Line); $($end.Text)"

    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Service $Service -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
    if (Get-Service $Service -ErrorAction SilentlyContinue) { Fail "service $Service still registered after uninstall" @($Log) }
    # Whatever ports the install had: the uninstall is given none.
    $left = @(Get-NetFirewallRule -DisplayName "Blue Onyx Prism*" -ErrorAction SilentlyContinue | ForEach-Object { $_.DisplayName })
    if ($left.Count -gt 0) { Fail "firewall rules still present after uninstall: $($left -join ', ')" @($Log) }
    if (Test-Path $ProgDir) {
        $left = (Get-ChildItem -Path $ProgDir -Recurse -Force | ForEach-Object { $_.FullName }) -join ", "
        Fail "$ProgDir still present after uninstall ($left)" @($Log)
    }
    if (Get-ItemProperty -Path $RunKey -Name BlueOnyxPrismTray -ErrorAction SilentlyContinue) { Fail "Run value BlueOnyxPrismTray still present after uninstall" @($Log) }
    if (Test-Path $StartMenu) { Fail "Start Menu folder $StartMenu still present after uninstall" @($Log) }
    if (Test-Path $ProductKey) { Fail "$ProductKey still present after uninstall" @($Log) }
    if (Test-Path $EventSourceKey) { Fail "event log source key $EventSourceKey still present after uninstall" @($Log) }
    if (@(Get-AppsEntries).Count -gt 0) { Fail "Apps & features entry still present after uninstall" @($Log) }
    if ($Properties -contains "KEEPDATA=1" -or $Properties -notcontains "REMOVEDATA=1") {
        Assert-DataKept $Log
    } elseif (Test-Path $DataDir) {
        $left = (Get-ChildItem -Path $DataDir -Recurse -Force | Select-Object -First 20 | ForEach-Object { $_.FullName }) -join ", "
        Fail "$DataDir still present after uninstall ($left)" @($Log)
    }
}

# ---- Refusals: nothing installed, nothing changed ------------------------------------------------

# What scripts\data_folder.ps1 writes before every refusal (WixQuietExec copies it into the log).
$StopMarker = "Blue Onyx Prism setup stopped:"

function Assert-NoProduct([string]$Log) {
    if (Get-Service $Service -ErrorAction SilentlyContinue) { Fail "service $Service is registered after a refused install" @($Log) }
    if (@(Get-AppsEntries).Count -gt 0) { Fail "an Apps & features entry exists after a refused install" @($Log) }
    if (Test-Path -LiteralPath $ProgDir) {
        $left = (Get-ChildItem -LiteralPath $ProgDir -Recurse -Force | Select-Object -First 20 | ForEach-Object { $_.FullName }) -join ", "
        Fail "$ProgDir exists after a refused install ($left)" @($Log)
    }
}

# Everything a refused install must leave as it was: attributes, owner and DACL (SDDL) of $Path
# and of everything below it, and every file's SHA-256. $Path must be a real folder.
function Get-FolderState([string]$Path) {
    $lines = @("$Path|$([System.IO.File]::GetAttributes($Path))|$((Get-Acl -LiteralPath $Path).Sddl)")
    foreach ($item in @(Get-ChildItem -LiteralPath $Path -Recurse -Force | Sort-Object FullName)) {
        $hash = ""
        if (-not $item.PSIsContainer) { $hash = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash }
        $lines += "$($item.FullName)|$($item.Attributes)|$((Get-Acl -LiteralPath $item.FullName).Sddl)|$hash"
    }
    return ($lines -join "`n")
}

# msiexec /i with $Extra must exit 1603 with $Expect in its log and install nothing.
function Install-Refused([string]$What, [string]$Log, [string[]]$Extra, [string]$Expect) {
    Write-Host "$(Get-Date -Format 'HH:mm:ss') == refused: $What"
    $rc = Run-Msiexec "/i ($What)" (@("/i", $Msi, "/qn", "/norestart", "/l*v", $Log, "PORT=$Port", "HTTPS_PORT=$HttpsPort") + $Extra) $Log
    if ($rc -ne 1603) { Fail "msiexec /i ($What) exited with $rc $(Get-MsiexecMeaning $rc), expected 1603 (refused)" @($Log) }
    $hit = @(Select-String -LiteralPath $Log -SimpleMatch $Expect)
    if ($hit.Count -eq 0) { Fail "the log of the refused install ($What) has no '$Expect'" @($Log) }
    Write-Host "Refused (1603): $($hit[0].Line.Trim())"
    Assert-NoProduct $Log
}

$Rand = [guid]::NewGuid().ToString("N").Substring(0, 8)

function Invoke-Round1 {
    Write-Phase "round 1: refusals, then a fresh install raced by a non-admin"
    # ---- 1a. Refused with nothing changed ----------------------------------------------------
    # A folder the junctions point at, with a file in it: what an attacker would aim the install at.
    $JunctionTarget = "C:\BopJunctionTarget-$Rand"
    New-Item -ItemType Directory -Path $JunctionTarget | Out-Null
    Set-Content -LiteralPath (Join-Path $JunctionTarget "victim.txt") -Value "must stay"
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir exists before the test: the runner is not clean" }

    # Another folder: refused before anything is installed (setup runs programs from it as SYSTEM).
    $Elsewhere = "C:\BopElsewhere-$Rand\"
    Install-Refused "INSTALLFOLDER=$Elsewhere" (Join-Path (Get-Location) "msi-refused-installfolder.log") @("INSTALLFOLDER=$Elsewhere") "Blue Onyx Prism installs only into"
    if (Test-Path -LiteralPath $Elsewhere) { Fail "$Elsewhere was made by a refused install" }
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir was made by an install refused for its INSTALLFOLDER" }

    # Another data folder (DATADIR=, which the service's --config follows): refused by
    # scripts\data_folder.ps1, which compares the folder it is given with the known one.
    $OtherData = "C:\BopOtherData-$Rand\"
    Install-Refused "DATADIR=$OtherData" (Join-Path (Get-Location) "msi-refused-datadir.log") @("DATADIR=$OtherData") "setup was given the data folder C:\BopOtherData-$Rand"
    if (Test-Path -LiteralPath $OtherData) { Fail "$OtherData was made by a refused install" }
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir was made by an install refused for its DATADIR" }

    # A data folder another account made first, with a file in it (as a non-admin: owned by that
    # account, ProgramData's permissions inherited).
    $code = Invoke-AsNonAdmin "mkdir `"$DataDir`" && echo planted> `"$DataDir\blue_onyx_prism_config_service.json`""
    if ($code -ne 0) { Fail "a non-admin could not make $DataDir (cmd exit $code): the case below would test nothing" }
    $owner = Get-OwnerSid $DataDir
    if ($owner -eq "S-1-5-32-544" -or $owner -eq "S-1-5-18") { Fail "the folder the non-admin made is owned by ${owner}: the case below would test nothing" }
    $before = Get-FolderState $DataDir
    $log = Join-Path (Get-Location) "msi-refused-foreign-owner.log"
    Install-Refused "data folder owned by $owner" $log @() $StopMarker
    if ((Get-FolderState $DataDir) -cne $before) { Fail "the refused install changed $DataDir`n--- before:`n$before`n--- after:`n$(Get-FolderState $DataDir)" @($log) }
    Write-Host "$DataDir (owner $owner) and the file planted in it are unchanged."
    Remove-Item -LiteralPath $DataDir -Recurse -Force

    # A data folder that is a junction (made by a non-admin): refused, its target untouched.
    $code = Invoke-AsNonAdmin "mklink /J `"$DataDir`" `"$JunctionTarget`""
    if ($code -ne 0 -or -not (Test-ReparsePoint $DataDir)) { Fail "a non-admin could not make $DataDir a junction (cmd exit $code): the case below would test nothing" }
    $before = Get-FolderState $JunctionTarget
    $log = Join-Path (Get-Location) "msi-refused-junction.log"
    Install-Refused "data folder is a junction" $log @() $StopMarker
    if (-not (Test-ReparsePoint $DataDir)) { Fail "$DataDir is no longer the junction it was" @($log) }
    if ((Get-FolderState $JunctionTarget) -cne $before) { Fail "the refused install changed the junction's target $JunctionTarget`n--- before:`n$before`n--- after:`n$(Get-FolderState $JunctionTarget)" @($log) }
    Write-Host "The junction and its target $JunctionTarget are unchanged."
    # rmdir of a junction removes the junction, never what it points at.
    & cmd.exe /d /c rmdir "$DataDir"
    if (Test-Path -LiteralPath $DataDir) { Fail "could not remove the junction $DataDir" }

    # ---- 1b. A fresh install while a non-admin races to make the new folder a junction -------

    $RacerWork = Join-Path ([System.IO.Path]::GetTempPath()) "bop-racer-$Rand"


    # Control: the racer converts a folder that inherits ProgramData's permissions (as main's MSI made
    # the data folder before setting its ACL), when it appears after the racer started.
    Write-Phase "round 1: racer control"
    $Control = Join-Path $env:ProgramData "BopRaceControl-$Rand"
    $racer = Start-JunctionRacer -Path $Control -Target $JunctionTarget -Work (Join-Path $RacerWork "control") -Seconds 120
    $Racers.Add($racer.Process)
    Wait-RacerReady $racer
    New-Item -ItemType Directory -Path $Control | Out-Null
    $deadline = (Get-Date).AddSeconds(30)
    while (-not (Test-Path -LiteralPath $racer.Log) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    $result = Stop-Racer $racer
    Write-Host "Racer control on $Control`: $result"
    if (-not $result.StartsWith("converted ") -or -not (Test-ReparsePoint $Control)) {
        Fail "the junction racer did not convert $Control, a folder with ProgramData's permissions: it cannot show anything about the install"
    }
    & cmd.exe /d /c rmdir "$Control"

    # The install: the folder exists only with its protected DACL, owned by Administrators, so every
    # try must fail with access denied (5). Any other error means the racer opened it for writing
    # (145, not empty, would be luck, not protection).
    Write-Phase "round 1: fresh install with the racer"
    $racer = Start-JunctionRacer -Path $DataDir -Target $JunctionTarget -Work (Join-Path $RacerWork "install") -Seconds 600
    $Racers.Add($racer.Process)
    Wait-RacerReady $racer
    $targetBefore = Get-FolderState $JunctionTarget
    Install-AndCheck $InstallLog
    $result = Stop-Racer $racer
    Write-Host "Racer on $DataDir during the install: $result"
    if ($result -notmatch '^not-converted seen=True tries=(\d+) tries-while-empty=\d+ errors=5:(\d+) admin=False$' -or [int64]$Matches[1] -lt 1 -or $Matches[1] -ne $Matches[2]) {
        Fail "the junction racer's result is '$result', expected every try on $DataDir refused with access denied (5)" @($InstallLog)
    }
    if ((Get-FolderState $JunctionTarget) -cne $targetBefore) { Fail "$JunctionTarget changed during the install" @($InstallLog) }
    Write-Phase "round 1: uninstall with REMOVEDATA=1"
    Uninstall-AndCheck $UninstallLog @("REMOVEDATA=1")

    # Round 1 used these; nothing later does.
    Remove-Item -LiteralPath $JunctionTarget -Recurse -Force
    Remove-Item -LiteralPath $RacerWork -Recurse -Force -ErrorAction SilentlyContinue
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 1 passed: refused with nothing changed (another INSTALLFOLDER, a data folder another account made, a junction); a non-admin racing the fresh install was refused every time; REMOVEDATA=1 left nothing behind."
}

# ---- 2, 3. Install, plain uninstall: only the data stays -----------------------------------------
function Invoke-Round2 {
    Write-Phase "round 2: install"
    # No port given and none remembered: the MSI's own defaults, as after a double-click.
    Install-AndCheck (Join-Path (Get-Location) "msi-install-2.log") -PortArgs @() -RulePorts @(32168, 32169)
    Set-SeedFile
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 2 passed: installed, a seed file written."
}

function Invoke-Round3 {
    Write-Phase "round 3: plain uninstall"
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-default.log")
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 3 passed: a plain uninstall keeps the data."
}

# ---- 6, 7. Repair (/fa), each round on its own: install, seed, repair, check, REMOVEDATA=1 --------
# 7 repairs with the service running, as a user would. Before the stop waited (main.wxs,
# BlueOnyxPrismServiceStop, then BopWaitServiceExit for the process), that repair replaced the files
# while the service was still exiting and took the whole hosted runner down ("lost communication",
# no log). The repair's log must hold BopWaitServiceExit's line (and every uninstall's log its
# twin's, BopWaitServiceExitOnRemove, Uninstall-AndCheck). A round given more than once
# (SMOKE_ROUNDS "7,7,7") writes its logs as msi-*-7.log, msi-*-7.2.log, ...
$RepairRuns = @{}
# Installed with ports of its own, which the repair keeps whatever it is given ($PortArgs): the
# rules are found by the port in their name, so another one would leave the old rules behind.
function Invoke-Repair([int]$Round, [string]$What, [string[]]$PortArgs, [scriptblock]$Before) {
    $ports = @($OtherPort, $OtherHttpsPort)
    $RepairRuns[$Round] = 1 + $RepairRuns[$Round]
    $tag = if ($RepairRuns[$Round] -gt 1) { "$Round.$($RepairRuns[$Round])" } else { "$Round" }
    Write-Phase "round $tag`: install for the repair ($What)"
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir exists before round $tag" }
    Install-AndCheck (Join-Path (Get-Location) "msi-install-$tag.log") -PortArgs @("PORT=$OtherPort", "HTTPS_PORT=$OtherHttpsPort") -RulePorts $ports
    Set-SeedFile
    & $Before
    Write-Phase "round $tag`: repair (/fa, $What)"
    $log = Join-Path (Get-Location) "msi-repair-$tag.log"
    Install-AndCheck $log "/fa" -PortArgs $PortArgs -RulePorts $ports
    # Its output, not its command line, which the log holds too ("... stop wait: ' + $p.Count ...").
    $wait = @(Select-String -LiteralPath $log -Pattern 'Blue Onyx Prism stop wait: \d+ process')
    if ($wait.Count -eq 0) { Fail "the repair's log has no 'Blue Onyx Prism stop wait: <n> process(es)' line (BopWaitServiceExit did not run)" @($log) }
    if ($wait[0].Line -match 'could not be listed') { Fail "the repair's wait could not list the processes of the service's SID: $($wait[0].Line.Trim())" @($log) }
    Write-Host "::notice::round $tag $($wait[0].Line.Trim())"
    Assert-DataKept $log
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-$tag.log") @("REMOVEDATA=1")
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round $tag passed: a repair ($What) keeps the data."
}
function Invoke-Round6 {
    Invoke-Repair 6 "service stopped first" @("PORT=$Port", "HTTPS_PORT=$HttpsPort") {
        $end = Stop-ServiceAndWait $Service "round 6 Stop-Service"
        if (-not $end.Ended) { Fail $end.Text }
        Write-Host "::notice::$($end.Text)"
    }
}

# The MSI's wait (main.wxs, BopWaitServiceExit's line, as WixQuietExec starts it, here as this
# elevated administrator rather than SYSTEM) against the running service, with a 2 s limit instead
# of 60: it must count the service's process (its token's user is the service's virtual account,
# $svc in the line) once and, the service still running, exit 1. Every repair so far reached the wait after that process had ended, so
# this is what shows that the owner check finds the real service.
function Assert-WaitSeesService {
    $wxs = Get-Content -LiteralPath (Join-Path $PSScriptRoot "main.wxs") -Raw
    $m = [regex]::Match($wxs, '<SetProperty Id="BopWaitServiceExit"[^>]*?Value="([^"]*)"')
    if (-not $m.Success) { Fail "main.wxs has no BopWaitServiceExit SetProperty with a Value" }
    $line = $m.Groups[1].Value.Replace('&quot;', '"').Replace('[System64Folder]', "$env:SystemRoot\System32\")
    if ([regex]::Matches($line, [regex]::Escape('$limit = 60; ')).Count -ne 1) { Fail "BopWaitServiceExit's line has no single '`$limit = 60; ': $line" }
    $line = $line.Replace('$limit = 60; ', '$limit = 2; ')
    $cut = $line.IndexOf('" ', 1)
    $psi = New-Object System.Diagnostics.ProcessStartInfo $line.Substring(1, $cut - 1)
    $psi.Arguments = $line.Substring($cut + 2)
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    [void]$psi.EnvironmentVariables.Remove('PSModulePath')
    $proc = [System.Diagnostics.Process]::Start($psi)
    $err = $proc.StandardError.ReadToEndAsync()
    $out = $proc.StandardOutput.ReadToEndAsync()
    if (-not $proc.WaitForExit(60000)) { $proc.Kill(); Fail "the MSI's wait line did not end within 60 s with a 2 s limit" }
    $proc.WaitForExit()
    $text = "$($out.Result.Trim()) $($err.Result.Trim())".Trim()
    if ($proc.ExitCode -ne 1 -or $text -notmatch 'stop wait: 1 process\(es\) of the service account S-1-5-19 .*, 1 still running after' -or $text -match 'could not be listed') {
        $svcPid = (Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30).ProcessId
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$svcPid" -OperationTimeoutSec 30 -ErrorAction SilentlyContinue | Invoke-CimMethod -MethodName GetOwnerSid -OperationTimeoutSec 30 -ErrorAction SilentlyContinue
        Fail "the MSI's wait line did not see the running service (exit $($proc.ExitCode), expected 1): $text. Service pid $svcPid; GetOwnerSid: ReturnValue $($owner.ReturnValue), Sid '$($owner.Sid)'"
    }
    Write-Host "::notice::round 7 the MSI's wait against the running service (2 s limit): $text"
}

function Invoke-Round7 {
    Invoke-Repair 7 "service running" @() {
        $status = (Get-Service $Service).Status
        if ($status -ne 'Running') { Fail "the service is $status before the repair of round 7, expected Running" }
        Assert-WaitSeesService
        $status = (Get-Service $Service).Status
        if ($status -ne 'Running') { Fail "the service is $status after the wait check, expected Running" }
    }
}

# Starts the stopped service and waits until it is ready (200). $When ends the failure message.
function Start-ServiceReady([string]$When, [string]$Log) {
    Start-Service $Service
    $deadline = (Get-Date).AddSeconds(120)
    $code = 0
    while ($code -ne 200 -and (Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        try { $code = [int](Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/status" -UseBasicParsing -TimeoutSec 5).StatusCode } catch { $code = Get-HttpCode $_ }
    }
    if ($code -ne 200) { Fail "the service did not get ready (200) within 120 s $When (last: $code)" @($Log) }
}

function Invoke-Round4 {
    Write-Phase "round 4: over this MSI's folder, then a 0.2.0 folder and the manual step"
    # ---- 4. Over this MSI's folder; then a 0.2.0 folder: refused, then the README's manual step ------

    $Log3 = Join-Path (Get-Location) "msi-install-4.log"
    Install-AndCheck $Log3
    Assert-DataKept $Log3
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-4.log")

    Write-Phase "round 4: a 0.2.0 folder"
    Set-OlderVersionData
    $before = Get-FolderState $DataDir
    $log = Join-Path (Get-Location) "msi-refused-older.log"
    Install-Refused "a 0.2.0 data folder" $log @() $StopMarker
    if ((Get-FolderState $DataDir) -cne $before) { Fail "the refused install changed $DataDir" @($log) }
    Write-Host "$DataDir (0.2.0 permissions) is unchanged."

    # README "Upgrading from 0.2.0 or earlier": set the old folder aside, install, copy the dataset
    # back (never the config: the new install's own stays) with the README's robocopy, which skips
    # junctions and links (/XJ) and copies no permissions (/COPY:DAT), start the service. A junction
    # planted in the old dataset (as any account could, there) must not bring its target along.
    Write-Phase "round 4: the manual step"
    $Old = "$DataDir.old"
    Rename-Item -LiteralPath $DataDir -NewName (Split-Path -Leaf $Old)
    $Planted = "C:\BopPlanted-$Rand"
    New-Item -ItemType Directory -Path $Planted | Out-Null
    Set-Content -LiteralPath (Join-Path $Planted "secret.txt") -Value "not for the dataset"
    & cmd.exe /d /c mklink /J "$(Join-Path $Old 'dataset\planted')" "$Planted" | Out-Null
    if (-not (Test-ReparsePoint (Join-Path $Old "dataset\planted"))) { Fail "could not plant a junction in $Old\dataset" }
    $Log3b = Join-Path (Get-Location) "msi-install-4b.log"
    Install-AndCheck $Log3b
    $end = Stop-ServiceAndWait $Service "round 4 Stop-Service"
    if (-not $end.Ended) { Fail $end.Text @($Log3b) }
    Write-Host "::notice::$($end.Text)"
    $r = Invoke-Bounded -What "robocopy (README)" -File "robocopy.exe" -Arguments @((Join-Path $Old "dataset"), (Join-Path $DataDir "dataset"), "/E", "/XJ", "/COPY:DAT") -Seconds 120 -Capture
    if ($r.TimedOut -or $r.ExitCode -ge 8) { Fail "robocopy of the dataset failed (exit $($r.ExitCode)): $($r.Output + $r.Errors)" @($Log3b) }
    if (Test-Path -LiteralPath (Join-Path $DataDir "dataset\planted")) { Fail "robocopy brought the planted junction (or its target) into $DataDir\dataset" @($Log3b) }
    & cmd.exe /d /c rmdir "$(Join-Path $Old 'dataset\planted')"
    Remove-Item -LiteralPath $Planted -Recurse -Force
    Start-ServiceReady "after the dataset was copied back" $Log3b
    Assert-DataKept $Log3b
    Assert-Hardening $Log3b
    & cmd.exe /d /c rd /s /q "$Old"
    if (Test-Path -LiteralPath $Old) { Fail "could not remove $Old" }
    Write-Host "The manual step worked: installed with the dataset copied back."
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-keepdata.log") @("KEEPDATA=1", "REMOVEDATA=1")
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 4 passed: refused a 0.2.0 folder with nothing changed; the README's manual step works; KEEPDATA=1 keeps the data."
}

function Invoke-Round5 {
    Write-Phase "round 5: a token folder, then REMOVEDATA=1"
    # ---- 5. A token in tools\hf of a trusted folder: protected; REMOVEDATA=1 removes everything ------

    New-Item -ItemType Directory -Force -Path $TokenDir | Out-Null
    Set-Content -LiteralPath (Join-Path $TokenDir "token") -Value "not-a-real-token"
    $Log4 = Join-Path (Get-Location) "msi-install-5.log"
    Install-AndCheck $Log4
    Assert-TokenFolderProtected $Log4
    Write-Phase "round 5: the data folder delete raced by a non-admin"
    Assert-DeleteRace $Log4
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-removedata.log") @("REMOVEDATA=1")
    Assert-RemoveLine (Join-Path (Get-Location) "msi-uninstall-removedata.log")
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 5 passed: the token folder is protected; the delete never follows a link swapped in during it; REMOVEDATA=1 leaves nothing behind."
}

# ---- 8, 9. An installed version replaced by another MSI ------------------------------------------
# The upgrade's log ($Log) holds the wait lines of both versions, none with a process left: the old
# one's removal runs inside this install (RemoveExistingProducts, BopWaitServiceExitOnRemove), and
# Windows Installer writes its actions into the same log. One line only is a warning: the old
# version's removal then logged elsewhere, which this test cannot read.
function Assert-UpgradeWaits([int]$Round, [string]$Log) {
    $wait = @(Select-String -LiteralPath $Log -Pattern 'Blue Onyx Prism stop wait: \d+ process')
    if ($wait.Count -eq 0) { Fail "the upgrade's log has no 'Blue Onyx Prism stop wait: <n> process(es)' line" @($Log) }
    foreach ($w in $wait) {
        if ($w.Line -notmatch ', 0 still running after' -or $w.Line -match 'could not be listed') { Fail "a wait of the upgrade: $($w.Line.Trim())" @($Log) }
        Write-Host "::notice::round $Round upgrade: $($w.Line.Trim())"
    }
    if ($wait.Count -lt 2) { Write-Host "::warning::round ${Round}: the upgrade's log has $($wait.Count) wait line, expected 2 (the old version's removal and this install)" }
}

# The product $ProductCode ($What in the message) is no longer installed: msiInstallStateUnknown (-1).
function Assert-ProductGone([string]$ProductCode, [string]$What, [string]$Log) {
    $installer = New-Object -ComObject WindowsInstaller.Installer
    try {
        $state = Invoke-BopCom $installer 'ProductState' @($ProductCode) -Get
    } finally {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
    }
    if ($state -ne -1) { Fail "$What ($ProductCode) is still installed after the upgrade (state $state)" @($Log) }
}

# ---- 8. From a LocalService build to this one ----------------------------------------------------
# Every MSI before S1d ran the service as NT AUTHORITY\LocalService; this one runs it as its virtual
# account. CI has no package of such a build that has every other change of this one, so round 8
# makes one: a copy of this MSI with the service's StartName LocalService, version 0.0.1 and new
# product and package codes (msi-edit.ps1), which this MSI then upgrades (MajorUpgrade). The
# LocalService build's install checks what it always did (its process belongs to LocalService, and
# a LocalService process may open it for PROCESS_VM_READ, reported); the upgrade must change the
# account, keep the data and the HTTPS key (made by LocalService), and its log must hold the wait
# lines, none with a process left (the old version's removal runs BopWaitServiceExitOnRemove, this
# version's install BopWaitServiceExit, both counting LocalService and the virtual account).
function Invoke-Round8 {
    Write-Phase "round 8: a LocalService build"
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir exists before round 8" }
    # In the temp folder, never the working folder: release.yml runs this in dist/ and uploads
    # dist/*.msi, so a copy there became a release asset (0.3.0's first draft).
    $old = Join-Path ([System.IO.Path]::GetTempPath()) "blue-onyx-prism-localservice-$Rand.msi"
    $made = New-BopLocalServiceBuild $Msi $old
    if ($made.StartName -cne $LocalServiceAccount -or $made.ProductVersion -cne '0.0.1') { Fail "the LocalService build of $Msi says $($made.StartName), $($made.ProductVersion)" }
    Write-Host "Made $old (service account $($made.StartName), version $($made.ProductVersion), product $($made.ProductCode), package $($made.PackageCode))."
    Install-AndCheck (Join-Path (Get-Location) "msi-install-8-localservice.log") -Package $old -Account $LocalServiceAccount `
        -PortArgs @("PORT=$OtherPort", "HTTPS_PORT=$OtherHttpsPort") -RulePorts @($OtherPort, $OtherHttpsPort)
    Set-SeedFile
    $key = Join-Path $AuthDir "tls\key.pem"
    $keyHash = (Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash

    Write-Phase "round 8: this MSI over it"
    $log = Join-Path (Get-Location) "msi-upgrade-8.log"
    # An upgrade without ports: the rules keep the ones the old version was installed with.
    Install-AndCheck $log -PortArgs @() -RulePorts @($OtherPort, $OtherHttpsPort)
    Assert-UpgradeWaits 8 $log
    if ((Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash -ne $keyHash) { Fail "$key changed in the upgrade (the HTTPS certificate must stay)" @($log) }
    Assert-DataKept $log
    Assert-ProductGone $made.ProductCode "the LocalService build" $log
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-8.log") @("REMOVEDATA=1")
    Remove-Item -LiteralPath $old -Force -ErrorAction SilentlyContinue
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 8 passed: from a LocalService build, the service runs as its virtual account; the data, the HTTPS key and the firewall rules' ports stay."
}

# ---- 9. A second build of the same version over this one -----------------------------------------
# A version can be built twice (a draft, then the release): WiX gives each build a ProductCode of its
# own, so Windows Installer takes the second for another product unless the MSI upgrades its own
# version too (main.wxs, AllowSameVersionUpgrades). Without that both stayed installed: two Apps
# entries for one program folder and one service. The second build comes from -RebuiltDir, built by
# build-msi.ps1 like this one, never by msi-edit.ps1: that writes a ProductCode itself, which would
# hide whether WiX makes a new one per build.

# ProductCode and ProductVersion of an MSI, opened read-only. The database is released before the
# installer object (as in msi-edit.ps1), so msiexec finds the file closed.
function Get-MsiIdentity([string]$Path) {
    $installer = New-Object -ComObject WindowsInstaller.Installer
    try {
        # msiOpenDatabaseModeReadOnly (0).
        $db = (Invoke-BopCom $installer 'OpenDatabase' @($Path, 0))
        try {
            return [pscustomobject]@{
                ProductCode = @(Get-BopMsiColumn $db "SELECT ``Value`` FROM ``Property`` WHERE ``Property``='ProductCode'")[0]
                ProductVersion = @(Get-BopMsiColumn $db "SELECT ``Value`` FROM ``Property`` WHERE ``Property``='ProductVersion'")[0]
            }
        } finally {
            [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
        }
    } finally {
        [void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
    }
}

# SHA-256 of every file in the program folder, by its path in it.
function Get-ProgramHashes {
    $hashes = @{}
    foreach ($f in @(Get-ChildItem -LiteralPath $ProgDir -Recurse -File -Force)) {
        $hashes[$f.FullName.Substring($ProgDir.Length + 1)] = (Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash
    }
    return $hashes
}

# request_timeout_secs in the service's config, null without the key (as in upgrade-test.ps1).
function Get-TimeoutValue {
    $m = [regex]::Match((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*(\d+)')
    if ($m.Success) { return [int]$m.Groups[1].Value }
    return $null
}

function Invoke-Round9 {
    Write-Phase "round 9: two builds of one version"
    if (-not $RebuiltDir) { Fail "round 9 needs -RebuiltDir (SMOKE_REBUILT_DIR in smoke-test-installers.sh): a folder with a second MSI of this version and the four exes it was built from" }
    if (-not (Test-Path -LiteralPath $RebuiltDir -PathType Container)) { Fail "-RebuiltDir $RebuiltDir is not a folder" }
    if (Test-Path -LiteralPath $DataDir) { Fail "$DataDir exists before round 9" }
    $msis = @(Get-ChildItem -LiteralPath $RebuiltDir -File -Filter "*.msi")
    if ($msis.Count -ne 1) { Fail "-RebuiltDir $RebuiltDir has $($msis.Count) .msi files, expected 1" }
    $rebuilt = $msis[0].FullName
    $rebuiltExes = @{}
    foreach ($name in "blue-onyx-prism-service.exe", "blue-onyx-prism.exe", "blue-onyx-prism-tray.exe", "blue-onyx-prism-benchmark.exe") {
        $exe = Join-Path $RebuiltDir $name
        if (-not (Test-Path -LiteralPath $exe)) { Fail "-RebuiltDir $RebuiltDir has no $name" }
        $rebuiltExes[$name] = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash
    }
    $first = Get-MsiIdentity $Msi
    $second = Get-MsiIdentity $rebuilt
    Write-Host "First build: $Msi, version $($first.ProductVersion), product $($first.ProductCode)."
    Write-Host "Second build: $rebuilt, version $($second.ProductVersion), product $($second.ProductCode)."
    if ($second.ProductVersion -cne $first.ProductVersion) { Fail "the second build is version $($second.ProductVersion), the first $($first.ProductVersion): round 9 needs two builds of one version" }
    if ($second.ProductCode -eq $first.ProductCode) { Fail "both builds have the ProductCode $($first.ProductCode): WiX made no new one for the second build, so this is no upgrade (msiexec would only repair the installed product)" }

    $firstLog = Join-Path (Get-Location) "msi-install-9.log"
    Install-AndCheck $firstLog -PortArgs @("PORT=$OtherPort", "HTTPS_PORT=$OtherHttpsPort") -RulePorts @($OtherPort, $OtherHttpsPort)
    Set-SeedFile
    $key = Join-Path $AuthDir "tls\key.pem"
    $keyHash = (Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash
    $files = Get-ProgramHashes
    # Install-AndCheck writes these two itself, after every install: they say nothing about the MSI.
    $files.Remove("openvino\placeholder.dll")
    $files.Remove("blue_onyx_prism_config.json")
    foreach ($name in $rebuiltExes.Keys) {
        if (-not $files.ContainsKey($name)) { Fail "$name is not in $ProgDir after the first build's install" @($firstLog) }
        if ($files[$name] -eq $rebuiltExes[$name]) { Fail "both builds have the same ${name}: the check that the second one's was installed would show nothing" @($firstLog) }
    }

    # A config edit, made with the service stopped. The service is ready again before the upgrade,
    # which then stops it as a user's would.
    $timeoutEdit = 23 # request_timeout_secs: not the default (15), so a reset to defaults shows
    $end = Stop-ServiceAndWait $Service "round 9 Stop-Service"
    if (-not $end.Ended) { Fail $end.Text @($firstLog) }
    Write-Host "::notice::$($end.Text)"
    if ($null -eq (Get-TimeoutValue)) { Fail "$Config has no request_timeout_secs to edit (the service writes every key on its first start)" @($firstLog) }
    [System.IO.File]::WriteAllText($Config, [regex]::Replace((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*\d+', "`"request_timeout_secs`": $timeoutEdit"))
    Start-ServiceReady "after the config edit" $firstLog
    $value = Get-TimeoutValue
    if ($value -ne $timeoutEdit) { Fail "the first build dropped the config edit before the upgrade (request_timeout_secs is '$value')" @($firstLog) }

    Write-Phase "round 9: the second build over the first"
    $log = Join-Path (Get-Location) "msi-upgrade-9.log"
    # Its first check is the number of installed products. PORT on the command line wins over the
    # remembered port, also when it is the default; HTTPS_PORT, not given, stays.
    Install-AndCheck $log -Package $rebuilt -PortArgs @("PORT=$Port") -RulePorts @($Port, $OtherHttpsPort)
    $version = @(Get-AppsEntries)[0].DisplayVersion
    if ($version -ne $second.ProductVersion) { Fail "the Apps entry says version $version, expected $($second.ProductVersion)" @($log) }
    Assert-ProductGone $first.ProductCode "the first build" $log
    Assert-UpgradeWaits 9 $log

    $now = Get-ProgramHashes
    foreach ($name in @($files.Keys | Sort-Object)) {
        if (-not $now.ContainsKey($name)) { Fail "$name is gone from $ProgDir after the second build's install" @($log) }
        if ($rebuiltExes.ContainsKey($name)) {
            if ($now[$name] -ne $rebuiltExes[$name]) { Fail "$ProgDir\$name is not the second build's" @($log) }
        } elseif ($now[$name] -ne $files[$name]) {
            Fail "$ProgDir\$name changed, though both builds have the same file" @($log)
        }
    }
    Write-Host "All $($files.Count) program files are there; the $($rebuiltExes.Count) exes are the second build's, the others unchanged."
    $value = Get-TimeoutValue
    if ($value -ne $timeoutEdit) { Fail "the config edit is gone: request_timeout_secs is '$value', was $timeoutEdit" @($log) }
    if ((Get-FileHash -LiteralPath $key -Algorithm SHA256).Hash -ne $keyHash) { Fail "$key changed in the upgrade (the HTTPS certificate must stay)" @($log) }
    Assert-DataKept $log
    Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-9.log") @("REMOVEDATA=1") -Package $rebuilt
    Write-Host "$(Get-Date -Format 'HH:mm:ss') Round 9 passed: a second build of version $($second.ProductVersion) replaces the first; the config edit, the data and the HTTPS key stay; PORT on its command line wins over the remembered port."
}

$RoundList = @($Rounds -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
foreach ($n in $RoundList) {
    if ($n -notmatch '^[1-9]$') { Fail "-Rounds: unknown round '$n' (1 to 9)" }
}
foreach ($n in $RoundList) { & "Invoke-Round$n" }
Write-Host "SMOKE TEST PASSED (rounds $($RoundList -join ', '))."
