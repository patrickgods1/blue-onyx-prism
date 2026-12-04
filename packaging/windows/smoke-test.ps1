#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Install / run / uninstall smoke test for the Blue Onyx Prism MSI (CI; modifies the machine).
    Installs six times: an uninstall with REMOVEDATA=1 must leave nothing behind; a plain one
    keeps only the data folder, a seeded dataset file included; an install over that data with an
    older version's ACL corrects it and moves its runtime, tool and auth folders aside (one owned
    by LocalService, one by Users), and KEEPDATA=1 (old scripts) keeps it again, even with
    REMOVEDATA=1; an install over a protected data folder moves a junction at auth (its target
    untouched) and a config another account owns aside; one over a data folder another account
    owns moves it aside whole; a last install over a protected folder with a saved token protects
    the token folder, and REMOVEDATA=1 removes everything. Each install also
    checks the data folder's DACL, the auth folder's protected DACL, the service's required
    privileges, both firewall rules' scope and profiles, that the service runs on the Visual
    C++ runtime installed next to it, and the web UI: HTTPS answers behind a sign-in, the plain
    port sends browsers there, and `setup-code` prints the first account's code from the
    protected auth folder. Needs PowerShell 7 (-SkipCertificateCheck, -SkipHttpErrorCheck).
.PARAMETER Msi
    Path of the MSI to test.
.PARAMETER Port
    HTTP port the service listens on (default 32168).
.PARAMETER HttpsPort
    HTTPS port of the web UI, for its firewall rule (default 32169).
#>
param(
    [Parameter(Mandatory)][string]$Msi,
    [int]$Port = 32168,
    [int]$HttpsPort = 32169
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
# Invoke-Bounded, Show-Diagnostics: every program this test starts has a time limit, and a hang or
# a failed check prints the machine's state before the test fails.
. (Join-Path $PSScriptRoot "bounded.ps1")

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
$FirewallRules = @("Blue Onyx Prism ($Port)", "Blue Onyx Prism HTTPS ($HttpsPort)")
# Stands for what no download brings back (dataset frames, reviewed labels, training runs). In a
# folder of its own: nothing the service prunes walks it.
$SeedFile = Join-Path $DataDir "dataset\smoke-test\frame.labels.json"
$SeedText = "reviewed labels"
$InstallLog = Join-Path (Get-Location) "msi-install.log"
$UninstallLog = Join-Path (Get-Location) "msi-uninstall.log"

function Fail([string]$Message, [string[]]$Logs = @()) {
    Write-Host "SMOKE TEST FAILED: $Message"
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

# $Expected: account -> rights. Exactly these ACEs, none inherited: the DACL is protected.
function Assert-ExactDacl([string]$Path, [hashtable]$Expected, [string[]]$Logs) {
    $aces = @(Get-Aces $Path $Logs)
    foreach ($ace in $aces) {
        if ($ace.Rights -match '\(I\)') { Fail "$Path has an inherited ACE: $($ace.Account):$($ace.Rights)" $Logs }
        if ($Expected[$ace.Account] -cne $ace.Rights) {
            Fail "$Path has $($ace.Account):$($ace.Rights), expected '$($Expected[$ace.Account])'" $Logs
        }
    }
    if ($aces.Count -ne $Expected.Count) { Fail "$Path has $($aces.Count) ACEs, expected $($Expected.Count)" $Logs }
}

function Assert-Hardening([string]$Log) {
    Assert-ExactDacl $DataDir @{
        $Administrators = "(OI)(CI)(F)"
        $LocalSystem    = "(OI)(CI)(F)"
        $LocalService   = "(OI)(CI)(M)"
        $BuiltinUsers   = "(OI)(NP)(RX)"
    } @($Log)
    # What the service created inherits that, on an upgrade too: Users read the config (the tray
    # needs its port), never write it, and get nothing in the folders (frames, labels, logs).
    Assert-NoUserWrite $Config @($Log)
    # The owner from the SDDL text, as the MSI reads it (data_folder_trust.ps1).
    $sddl = (Get-Acl -LiteralPath $DataDir).Sddl
    if ($sddl -notlike "O:BA?:*" -and $sddl -notlike "O:SY?:*") { Fail "$DataDir is not owned by Administrators or SYSTEM ($($sddl.Substring(0, [Math]::Min(40, $sddl.Length))))" @($Log) }
    foreach ($sub in @(Get-ChildItem -LiteralPath $DataDir -Directory -Force)) {
        $subSids = @((Get-Acl -LiteralPath $sub.FullName).Access | ForEach-Object {
            $_.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value })
        if ($subSids -contains "S-1-5-32-545") { Fail "$($sub.FullName) has an entry for Users (S-1-5-32-545)" @($Log) }
    }
    Write-Host "Data folder DACL is protected; Users read only its own files, nothing below."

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

    # The HTTP port (Blue Iris) and the HTTPS port (web UI): the same scope and profiles.
    foreach ($name in $FirewallRules) {
        $rules = @(Get-NetFirewallRule -DisplayName $name)
        if ($rules.Count -ne 1) { Fail "$($rules.Count) firewall rules named '$name', expected 1" @($Log) }
        $scope = @(($rules[0] | Get-NetFirewallAddressFilter).RemoteAddress)
        $outside = @($scope | Where-Object { $_ -notlike "LocalSubnet*" })
        if ($scope.Count -eq 0 -or $outside.Count -gt 0) { Fail "firewall rule '$name' remote addresses are '$($scope -join ', ')', expected LocalSubnet" @($Log) }
        $fwProfiles = "$($rules[0].Profile)"
        if ($fwProfiles -ne "Domain, Private") { Fail "firewall rule '$name' profiles are '$fwProfiles', expected 'Domain, Private'" @($Log) }
        Write-Host "Firewall rule '$name': $($scope -join ', '), $fwProfiles."
    }

    # <data root>\auth (HTTPS key): its own protected DACL, nothing for Users.
    if (-not (Test-Path $AuthDir)) { Fail "$AuthDir was not created" @($Log) }
    Assert-ExactDacl $AuthDir @{
        $Administrators = "(OI)(CI)(F)"
        $LocalSystem    = "(OI)(CI)(F)"
        $LocalService   = "(OI)(CI)(M)"
    } @($Log)
    $authSids = @((Get-Acl -LiteralPath $AuthDir).Access | ForEach-Object {
        $_.IdentityReference.Translate([System.Security.Principal.SecurityIdentifier]).Value })
    if ($authSids -contains "S-1-5-32-545") { Fail "$AuthDir has an entry for Users (S-1-5-32-545)" @($Log) }
    Write-Host "Auth folder DACL is protected; Users have no access."
}

# Give $Path (that entry only, never a walk) to $Sid (an elevated icacls can set an owner it is
# not); Set-ForeignOwner: the Users group, as an entry a local account made before the install is
# owned.
function Set-Owner([string]$Path, [string]$Sid) {
    $r = Invoke-Bounded -What "icacls '$Path' (owner $Sid)" -File "icacls.exe" -Arguments @($Path, "/setowner", "*$Sid", "/C", "/Q") -Seconds 60 -Capture
    if ($r.TimedOut) { Fail "icacls '$Path' /setowner did not finish within 60 s (killed)" }
    if ($r.ExitCode -ne 0) { Fail "icacls '$Path' /setowner exited with $($r.ExitCode)`: $($r.Output + $r.Errors)" }
}
function Set-ForeignOwner([string]$Path) { Set-Owner $Path "S-1-5-32-545" }

# What an older version (0.1.0 / 0.2.0) left: the data folder inherits from ProgramData, Users can
# write in every folder below it, a saved token sits in tools\hf with no ACL of its own, the
# runtime folder is owned by LocalService (the service downloaded it) but holds a "DLL" a local
# account planted, so does a staged update of it (.openvino.pending), and an auth folder a local
# account made. The install moves the rebuildable
# folders (openvino, onnxruntime, tools, cache, auth) aside whatever their owner, and keeps the
# rest of the data.
$PlantedRuntime = Join-Path $DataDir "openvino"
$PlantedPending = Join-Path $DataDir ".openvino.pending"
function Set-OlderVersionData {
    $r = Invoke-Bounded -What "icacls '$DataDir' (older ACL)" -File "icacls.exe" -Arguments @($DataDir, "/inheritance:e", "/grant", "*S-1-5-32-545:(OI)(CI)M", "/Q") -Seconds 60 -Capture
    if ($r.TimedOut) { Fail "icacls '$DataDir' did not finish within 60 s (killed)" }
    if ($r.ExitCode -ne 0) { Fail "icacls '$DataDir' exited with $($r.ExitCode)`: $($r.Output + $r.Errors)" }
    New-Item -ItemType Directory -Force -Path $TokenDir | Out-Null
    Set-Content -Path (Join-Path $TokenDir "token") -Value "not-a-real-token"
    if (Test-Path -LiteralPath $PlantedRuntime) { Remove-Item -LiteralPath $PlantedRuntime -Recurse -Force }
    New-Item -ItemType Directory -Force -Path $PlantedRuntime | Out-Null
    $dll = Join-Path $PlantedRuntime "planted.dll"
    Set-Content -Path $dll -Value "not a dll"
    Set-ForeignOwner $dll
    Set-Owner $PlantedRuntime "S-1-5-19"
    # A staged update the service would swap in at its next start.
    if (Test-Path -LiteralPath $PlantedPending) { Remove-Item -LiteralPath $PlantedPending -Recurse -Force }
    New-Item -ItemType Directory -Path $PlantedPending | Out-Null
    Set-Content -Path (Join-Path $PlantedPending "planted.dll") -Value "not a dll"
    Set-Owner $PlantedPending "S-1-5-19"
    if (Test-Path -LiteralPath $AuthDir) { Remove-Item -LiteralPath $AuthDir -Recurse -Force }
    New-Item -ItemType Directory -Path $AuthDir | Out-Null
    Set-Content -Path (Join-Path $AuthDir "planted") -Value "planted"
    Set-ForeignOwner $AuthDir
}

# The entries the install renamed to <name>.untrusted-<time>-<random> in $Parent.
function Get-MovedAside([string]$Parent, [string]$Name) {
    return @(Get-ChildItem -LiteralPath $Parent -Force | Where-Object { $_.Name -like "$Name.untrusted-*" })
}

# One <Name>.untrusted-* in the data folder, holding $File; then removed (a link: only the link).
function Assert-OneMovedAside([string]$Name, [string]$File, [string]$Log) {
    $moved = @(Get-MovedAside $DataDir $Name)
    if ($moved.Count -ne 1) { Fail "expected one $Name.untrusted-* in $DataDir, found $($moved.Count)" @($Log) }
    if (-not (Test-Path -LiteralPath (Join-Path $moved[0].FullName $File))) { Fail "$($moved[0].FullName) lost $File" @($Log) }
    Remove-Item -LiteralPath $moved[0].FullName -Recurse -Force
}

function Assert-OlderDataMovedAside([string]$Log) {
    Assert-OneMovedAside "openvino" "planted.dll" $Log
    if (Test-Path (Join-Path $PlantedRuntime "planted.dll")) { Fail "$PlantedRuntime still holds the planted file" @($Log) }
    Assert-OneMovedAside ".openvino.pending" "planted.dll" $Log
    if (Test-Path -LiteralPath $PlantedPending) { Fail "$PlantedPending is still there" @($Log) }
    Assert-OneMovedAside "auth" "planted" $Log
    if (Test-Path (Join-Path $AuthDir "planted")) { Fail "$AuthDir still holds the planted file" @($Log) }
    Assert-OneMovedAside "tools" "hf\token" $Log
    if (Test-Path (Join-Path $TokenDir "token")) { Fail "$TokenDir still holds the old token" @($Log) }
    Write-Host "An older version's runtime (owned by LocalService), auth (owned by Users) and tools folders were moved aside; the data stayed."
}

# Over a protected data folder (this version's): a junction at auth pointing at a folder outside,
# and a config another account replaced (it names a runtime folder of its own). Phase After moves
# both aside; the junction's target keeps its files and its ACL; the service writes a new config.
$JunctionTarget = Join-Path $env:TEMP "bop-smoke-auth-target"
$PlantedConfig = '{"openvino_dir": "C:\\Users\\Public\\planted"}'
function Set-PlantedEntries {
    if (Test-Path -LiteralPath $AuthDir) { Remove-Item -LiteralPath $AuthDir -Recurse -Force }
    if (Test-Path -LiteralPath $JunctionTarget) { Remove-Item -LiteralPath $JunctionTarget -Recurse -Force }
    New-Item -ItemType Directory -Path $JunctionTarget | Out-Null
    Set-Content -Path (Join-Path $JunctionTarget "keep.txt") -Value "keep"
    New-Item -ItemType Junction -Path $AuthDir -Target $JunctionTarget | Out-Null
    $script:JunctionTargetSddl = (Get-Acl -LiteralPath $JunctionTarget).Sddl
    Remove-Item -LiteralPath $Config -Force
    Set-Content -Path $Config -Value $PlantedConfig
    Set-ForeignOwner $Config
}

function Assert-PlantedEntriesMovedAside([string]$Log) {
    $moved = @(Get-MovedAside $DataDir "auth")
    if ($moved.Count -ne 1) { Fail "expected one auth.untrusted-* in $DataDir, found $($moved.Count)" @($Log) }
    if (-not ($moved[0].Attributes -like "*ReparsePoint*")) { Fail "$($moved[0].FullName) is not the junction" @($Log) }
    if (@(Get-ChildItem -LiteralPath $JunctionTarget -Force).Count -ne 1 -or -not (Test-Path (Join-Path $JunctionTarget "keep.txt"))) {
        Fail "the junction's target $JunctionTarget changed" @($Log)
    }
    if ((Get-Acl -LiteralPath $JunctionTarget).Sddl -ne $script:JunctionTargetSddl) { Fail "the ACL of the junction's target $JunctionTarget changed" @($Log) }
    if ((Get-Item -LiteralPath $AuthDir -Force).Attributes -like "*ReparsePoint*") { Fail "$AuthDir is still a link" @($Log) }
    # Only the link: rmdir of a junction never touches its target.
    & cmd.exe /c rmdir "$($moved[0].FullName)"
    Remove-Item -LiteralPath $JunctionTarget -Recurse -Force
    $cfg = @(Get-MovedAside $DataDir "blue_onyx_prism_config_service.json")
    if ($cfg.Count -ne 1) { Fail "expected one blue_onyx_prism_config_service.json.untrusted-* in $DataDir, found $($cfg.Count)" @($Log) }
    if ((Get-Content -LiteralPath $cfg[0].FullName -Raw).Trim() -ne $PlantedConfig) { Fail "$($cfg[0].FullName) is not the planted config" @($Log) }
    if ((Get-Content -LiteralPath $Config -Raw) -like "*planted*") { Fail "$Config is still the planted one" @($Log) }
    Remove-Item -LiteralPath $cfg[0].FullName -Force
    Write-Host "A junction at auth (its target untouched) and a config another account owned were moved aside."
}

# This version's data folder (protected, owned by Administrators) with a token saved before
# tools\hf got an ACL of its own: ProtectTokenFolder protects it.
function Set-ProtectedDataWithToken {
    New-Item -ItemType Directory -Path $DataDir | Out-Null
    $r = Invoke-Bounded -What "icacls '$DataDir' (protected)" -File "icacls.exe" -Arguments @($DataDir, "/inheritance:r", "/grant:r", "*S-1-5-32-544:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F", "*S-1-5-19:(OI)(CI)M", "/Q") -Seconds 60 -Capture
    if ($r.TimedOut -or $r.ExitCode -ne 0) { Fail "icacls '$DataDir' (protected) failed: $($r.Output + $r.Errors)" }
    New-Item -ItemType Directory -Force -Path $TokenDir | Out-Null
    Set-Content -Path (Join-Path $TokenDir "token") -Value "not-a-real-token"
    Set-Owner $DataDir "S-1-5-32-544"
    Set-Owner (Join-Path $DataDir "tools") "S-1-5-32-544"
}

# A data folder another account owns (here the Users group): the install moves it aside whole and
# makes a fresh, protected one (data_folder_trust.ps1, phase Before).
function Assert-DataMovedAside([string]$Log) {
    $parent = Split-Path -Parent $DataDir
    $moved = @(Get-MovedAside $parent "BlueOnyxPrism")
    if ($moved.Count -ne 1) { Fail "expected one BlueOnyxPrism.untrusted-* in $parent, found $($moved.Count)" @($Log) }
    $seed = Join-Path $moved[0].FullName "dataset\smoke-test\frame.labels.json"
    if (-not (Test-Path $seed)) { Fail "$($moved[0].FullName) lost the seeded file" @($Log) }
    if (Test-Path $SeedFile) { Fail "$SeedFile is in the fresh data folder" @($Log) }
    Remove-Item -LiteralPath $moved[0].FullName -Recurse -Force
    Write-Host "A data folder owned by another account was moved aside whole; a fresh one was made."
}

function Assert-TokenFolderProtected([string]$Log) {
    Assert-ExactDacl $TokenDir @{
        $Administrators = "(OI)(CI)(F)"
        $LocalSystem    = "(OI)(CI)(F)"
        $LocalService   = "(OI)(CI)(RX)"
    } @($Log)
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

function Install-AndCheck([string]$Log) {
    Write-Host "Installing $Msi ..."
    $rc = Run-Msiexec "/i" @("/i", $Msi, "/qn", "/norestart", "/l*v", $Log, "PORT=$Port", "HTTPS_PORT=$HttpsPort") $Log
    if ($rc -ne 0 -and $rc -ne 3010) { Fail "msiexec /i exited with $rc $(Get-MsiexecMeaning $rc)" @($Log) }
    Note-RebootWanted $rc $Log

    $svc = Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30
    if (-not $svc) { Fail "service $Service does not exist after install" @($Log) }
    if ($svc.StartName -ne "NT AUTHORITY\LocalService") { Fail "service runs as '$($svc.StartName)', expected NT AUTHORITY\LocalService" @($Log) }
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

    foreach ($name in $FirewallRules) {
        if (-not (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue)) {
            Fail "firewall rule '$name' missing after install" @($Log)
        }
    }
    Assert-Hardening $Log
    Assert-WebUi $Log

    # Tray: exe, start-at-login Run value, Start Menu shortcut (the tray itself is not run: no desktop session in CI).
    if (-not (Test-Path $TrayExe)) { Fail "$TrayExe missing after install" @($Log) }
    $run = (Get-ItemProperty -Path $RunKey -Name BlueOnyxPrismTray -ErrorAction SilentlyContinue).BlueOnyxPrismTray
    if (-not $run) { Fail "Run value BlueOnyxPrismTray missing after install" @($Log) }
    if ($run -ne "`"$TrayExe`"") { Fail "Run value is '$run', expected '`"$TrayExe`"'" @($Log) }
    if (-not (Test-Path (Join-Path $StartMenu "Blue Onyx Prism.lnk"))) { Fail "Start Menu shortcut 'Blue Onyx Prism' missing" @($Log) }
    if (-not (Get-ChildItem -Path $StartMenu -Filter "Blue Onyx Prism Web UI*" -ErrorAction SilentlyContinue)) { Fail "Start Menu shortcut 'Blue Onyx Prism Web UI' missing" @($Log) }
    if (-not (Test-Path $ProductKey)) { Fail "$ProductKey missing after install" @($Log) }
    Write-Host "Tray exe, Run value, Start Menu shortcuts and registry key present."

    # What the console exe creates when run from the program folder (config, downloads): not
    # MSI files, so only the uninstall's folder cleanup removes them.
    New-Item -ItemType Directory -Force -Path (Join-Path $ProgDir "openvino") | Out-Null
    Set-Content -Path (Join-Path $ProgDir "openvino\placeholder.dll") -Value "x"
    Set-Content -Path (Join-Path $ProgDir "blue_onyx_prism_config.json") -Value "{}"
}

function Set-SeedFile {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $SeedFile) | Out-Null
    Set-Content -Path $SeedFile -Value $SeedText
    # Phase After keeps only top-level entries of Administrators, SYSTEM or LocalService; an
    # elevated process may create files owned by its own account (Windows' default owner for
    # administrators is the object creator), so the seed's top folder is given to Administrators.
    Set-Owner (Join-Path $DataDir "dataset") "S-1-5-32-544"
}

function Assert-DataKept([string]$Log) {
    if (-not (Test-Path $Config)) { Fail "$Config was removed" @($Log) }
    if (-not (Test-Path $SeedFile)) { Fail "$SeedFile was removed" @($Log) }
    if ((Get-Content -Path $SeedFile -Raw).Trim() -cne $SeedText) { Fail "$SeedFile was changed" @($Log) }
    Write-Host "Data folder kept: config and the seeded dataset file are there."
}

# $Properties: what is passed to msiexec. Only REMOVEDATA=1 may delete the data folder.
function Uninstall-AndCheck([string]$Log, [string[]]$Properties = @()) {
    Write-Host "Uninstalling ($($Properties -join ' ')) ..."
    $rc = Run-Msiexec "/x $($Properties -join ' ')" (@("/x", $Msi, "/qn", "/norestart", "/l*v", $Log) + $Properties) $Log
    if ($rc -ne 0 -and $rc -ne 3010) { Fail "msiexec /x exited with $rc $(Get-MsiexecMeaning $rc)" @($Log) }
    Note-RebootWanted $rc $Log

    $deadline = (Get-Date).AddSeconds(30)
    while ((Get-Service $Service -ErrorAction SilentlyContinue) -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 1 }
    if (Get-Service $Service -ErrorAction SilentlyContinue) { Fail "service $Service still registered after uninstall" @($Log) }
    foreach ($name in $FirewallRules) {
        if (Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue) {
            Fail "firewall rule '$name' still present after uninstall" @($Log)
        }
    }
    if (Test-Path $ProgDir) {
        $left = (Get-ChildItem -Path $ProgDir -Recurse -Force | ForEach-Object { $_.FullName }) -join ", "
        Fail "$ProgDir still present after uninstall ($left)" @($Log)
    }
    if (Get-ItemProperty -Path $RunKey -Name BlueOnyxPrismTray -ErrorAction SilentlyContinue) { Fail "Run value BlueOnyxPrismTray still present after uninstall" @($Log) }
    if (Test-Path $StartMenu) { Fail "Start Menu folder $StartMenu still present after uninstall" @($Log) }
    if (Test-Path $ProductKey) { Fail "$ProductKey still present after uninstall" @($Log) }
    if (Test-Path $EventSourceKey) { Fail "event log source key $EventSourceKey still present after uninstall" @($Log) }
    $arp = Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*", "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*" -ErrorAction SilentlyContinue |
        Where-Object { $_.PSObject.Properties["DisplayName"] -and $_.DisplayName -like "Blue Onyx Prism*" }
    if ($arp) { Fail "Apps & features entry still present after uninstall" @($Log) }
    if ($Properties -contains "KEEPDATA=1" -or $Properties -notcontains "REMOVEDATA=1") {
        Assert-DataKept $Log
    } elseif (Test-Path $DataDir) {
        $left = (Get-ChildItem -Path $DataDir -Recurse -Force | Select-Object -First 20 | ForEach-Object { $_.FullName }) -join ", "
        Fail "$DataDir still present after uninstall ($left)" @($Log)
    }
}

# 1. REMOVEDATA=1: nothing may be left behind.
Install-AndCheck $InstallLog
Uninstall-AndCheck $UninstallLog @("REMOVEDATA=1")
# 2. Over the deleted folder, then a plain uninstall, as from Settings > Apps: only the data stays.
Install-AndCheck (Join-Path (Get-Location) "msi-install-2.log")
Set-SeedFile
Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-default.log")
# 3. Over that data, with an older version's ACL: the install corrects it, moves the rebuildable
# folders aside and keeps the data. Then what an old script passes, and a REMOVEDATA that is not 1:
# both keep it.
Set-OlderVersionData
$Log3 = Join-Path (Get-Location) "msi-install-3.log"
Install-AndCheck $Log3
Assert-DataKept $Log3
Assert-OlderDataMovedAside $Log3
Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-keepdata.log") @("KEEPDATA=1", "REMOVEDATA=1")
# 3a. Over that protected folder: a junction at auth and a config another account owns are moved
# aside (phase After), the data kept.
Set-PlantedEntries
$Log3a = Join-Path (Get-Location) "msi-install-3a.log"
Install-AndCheck $Log3a
Assert-PlantedEntriesMovedAside $Log3a
Assert-DataKept $Log3a
Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-3a.log")
# 3b. That data folder owned by another account: moved aside whole, a fresh one made and protected.
Set-ForeignOwner $DataDir
$Log3b = Join-Path (Get-Location) "msi-install-3b.log"
Install-AndCheck $Log3b
Assert-DataMovedAside $Log3b
Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-3b.log") @("REMOVEDATA=1")
# 4. A protected data folder with a token saved before its folder got its own ACL: protected; then
# REMOVEDATA=1 also removes the protected token folder.
Set-ProtectedDataWithToken
$Log4 = Join-Path (Get-Location) "msi-install-4.log"
Install-AndCheck $Log4
Assert-TokenFolderProtected $Log4
Uninstall-AndCheck (Join-Path (Get-Location) "msi-uninstall-removedata.log") @("REMOVEDATA=1")

Write-Host "SMOKE TEST PASSED (a plain uninstall and KEEPDATA=1 keep only the data folder; a reinstall keeps its data, corrects an older ACL and moves its rebuildable folders, links and entries other accounts own aside; REMOVEDATA=1 leaves nothing behind)."
