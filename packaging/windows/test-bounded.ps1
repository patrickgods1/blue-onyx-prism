<#
.SYNOPSIS
    Checks packaging/windows/bounded.ps1 without administrator rights (run by
    tests/it/bounded_script.rs): Invoke-Bounded ends a program past its limit with every process
    it started, through its job, also one whose parent already ended (taskkill /T, by parent ids,
    missed that one); Enter-BopJob ends what a killed test started; Wait-ServiceProcessEnd
    measures when a held process ended and gives up at its limit; BopProcess says why an open
    failed; Get-BopUninstallWait holds an uninstall log's wait line against the process seen
    before it. Stand-ins are copies of
    PING.EXE under a name of their own in -Base. Ends with "all ok".
#>
param(
    [Parameter(Mandatory)][string]$Base
)
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "bounded.ps1")

$name = "bop-bounded-" + [guid]::NewGuid().ToString("N").Substring(0, 8)
$exe = Join-Path $Base "$name.exe"
Copy-Item -LiteralPath (Join-Path $env:SystemRoot "System32\PING.EXE") -Destination $exe

function Get-StandIns { return @(Get-Process -Name $name -ErrorAction SilentlyContinue) }
function Wait-NoStandIn([string]$What) {
    $deadline = (Get-Date).AddSeconds(10)
    while (@(Get-StandIns).Count -gt 0 -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
    $left = @(Get-StandIns)
    if ($left.Count -gt 0) {
        $left | ForEach-Object { $_.Kill() }
        throw "${What}: $($left.Count) stand-in(s) still running"
    }
}

# 1. A program past its limit: a cmd that leaves an orphan (its own child cmd started the stand-in
# and ended) and waits on a second stand-in. It first reads its input to the end (sort), which
# Invoke-Bounded closes only after the job holds it: what it starts is in the job however slow
# this machine is (Invoke-Bounded's note: a process started before the assignment is outside).
$inner = Join-Path $Base "inner.cmd"
$outer = Join-Path $Base "outer.cmd"
Set-Content -LiteralPath $inner -Encoding Ascii -Value "@start `"`" /b `"$exe`" -n 60 127.0.0.1 >nul"
Set-Content -LiteralPath $outer -Encoding Ascii -Value @(
    "@`"$env:SystemRoot\System32\sort.exe`" >nul",
    "@cmd /d /c `"$inner`"",
    "@`"$exe`" -n 60 127.0.0.1 >nul"
)
$cmd = Join-Path $env:SystemRoot "System32\cmd.exe"
$r = Invoke-Bounded -What "the tree" -File $cmd -Arguments @("/d", "/c", $outer) -Seconds 4 -NoDiagnostics
if (-not $r.TimedOut) { throw "the tree ended before its limit (exit $($r.ExitCode))" }
Wait-NoStandIn "Invoke-Bounded past its limit"
Write-Host "ok: Invoke-Bounded ends a program past its limit with every process it started, the orphan too"

# 2. Enter-BopJob: a PowerShell that entered its job and started a stand-in is killed; the
# stand-in ends with it.
$child = Join-Path $Base "child.ps1"
$bounded = Join-Path $PSScriptRoot "bounded.ps1"
# Under StrictMode, as every test that enters a job runs.
Set-Content -LiteralPath $child -Encoding Ascii -Value @(
    "Set-StrictMode -Version Latest",
    "`$ErrorActionPreference = 'Stop'",
    ". '$bounded'",
    "Enter-BopJob",
    "`$p = [System.Diagnostics.Process]::Start('$exe', '-n 60 127.0.0.1')",
    "Set-Content -LiteralPath '$Base\started' -Value `$p.Id",
    "Start-Sleep -Seconds 60"
)
$ps = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
$psi = New-Object System.Diagnostics.ProcessStartInfo $ps
$psi.Arguments = "-NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$child`""
$psi.UseShellExecute = $false
$holder = [System.Diagnostics.Process]::Start($psi)
$deadline = (Get-Date).AddSeconds(60)
while (-not (Test-Path -LiteralPath "$Base\started") -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 200 }
if (-not (Test-Path -LiteralPath "$Base\started")) { $holder.Kill(); throw "the child PowerShell started no stand-in within 60 s" }
if (@(Get-StandIns).Count -ne 1) { $holder.Kill(); throw "expected one stand-in running, found $(@(Get-StandIns).Count)" }
$holder.Kill()
$null = $holder.WaitForExit(15000)
Wait-NoStandIn "Enter-BopJob, its holder killed"
Write-Host "ok: Enter-BopJob ends what a killed test started"

# 3. Wait-ServiceProcessEnd: a held process that ends (about 2 s), and one past a 1 s limit.
$short = [System.Diagnostics.Process]::Start($exe, "-n 3 127.0.0.1")
$held = [BopProcess]::Open($short.Id)
if (-not $held) { throw "could not open the stand-in $($short.Id)" }
$since = Get-Date
$end = Wait-ServiceProcessEnd $held "short" $since 30
if (-not $end.Ended -or $end.Text -notmatch "^short: the service's process $($short.Id) ended \d+\.\d\d s after it returned$") { throw "short: $($end.Text)" }
$long = [System.Diagnostics.Process]::Start($exe, "-n 30 127.0.0.1")
$held = [BopProcess]::Open($long.Id)
$end = Wait-ServiceProcessEnd $held "long" (Get-Date) 1
$long.Kill()
if ($end.Ended -or $end.Text -ne "long: the service's process $($long.Id) still runs 1 s after it returned") { throw "long: $($end.Text)" }
# Ended before the moment given: negative, said as "before".
$gone = [System.Diagnostics.Process]::Start($exe, "-n 1 127.0.0.1")
$held = [BopProcess]::Open($gone.Id)
$null = $gone.WaitForExit(10000)
Start-Sleep -Milliseconds 300
$end = Wait-ServiceProcessEnd $held "gone" (Get-Date) 5
if (-not $end.Ended -or $end.Text -notmatch "ended \d+\.\d\d s before it returned$") { throw "gone: $($end.Text)" }
$none = Wait-ServiceProcessEnd $null "none" (Get-Date) 5
if (-not $none.Ended -or $none.Text -ne "none: no service process was running before it") { throw "none: $($none.Text)" }
if ($none.HadProcess -or $end.EndedAfter -or -not $end.HadProcess -or $end.ExitUtc -eq [datetime]::MinValue) { throw "the fields: none $($none.HadProcess), gone $($end.HadProcess) $($end.EndedAfter) $($end.ExitUtc)" }
Write-Host "ok: Wait-ServiceProcessEnd measures the end and gives up at its limit"

# 4. BopProcess.Open: an id no process has is error 87, the one failure Get-ServiceProcess
# answers with null (any other, access denied say, throws).
if ($null -ne [BopProcess]::Open($gone.Id) -and [BopProcess]::LastOpenError -ne 0) { throw "an open that worked left an error" }
$free = 0x7ffffffc
if ($null -ne [BopProcess]::Open($free) -or [BopProcess]::LastOpenError -ne 87) { throw "an id no process has: error $([BopProcess]::LastOpenError), expected 87" }
Write-Host "ok: BopProcess.Open says why it failed (87: no such process)"

# 5. Get-BopUninstallWait over uninstall logs as WixQuietExec writes them.
$log = Join-Path $Base "uninstall.log"
$cmdLine = "CustomActionData=... Write-Host ('Blue Onyx Prism stop wait: ' + `$p.Count + ' process(es) ...')"
function Write-Log([string[]]$Lines) { Set-Content -LiteralPath $log -Encoding Ascii -Value (@($cmdLine) + $Lines) }
function Wait-Line([int]$Seen, [datetime]$Listed, [int]$Left = 0) {
    return "WixQuietExec:  Blue Onyx Prism stop wait: $Seen process(es) of the service account S-1-5-19 after the stop (listed $($Listed.ToUniversalTime().ToString('o'))), $Left still running after 0.4 s (one still running stops an install, repair or upgrade, never an uninstall: restart Windows, then run setup again)"
}
$t = (Get-Date).ToUniversalTime()
$ended = [pscustomobject]@{ HadProcess = $true; ExitUtc = $t; EndedAfter = $false; Text = "x: ended" }
$late = [pscustomobject]@{ HadProcess = $true; ExitUtc = $t; EndedAfter = $true; Text = "x: ended 1.00 s after it returned" }
$nothing = [pscustomobject]@{ HadProcess = $false; ExitUtc = [datetime]::MinValue; EndedAfter = $false; Text = "x: none" }
$cases = @(
    @{ What = "no line (only the command line)"; Lines = @(); End = $ended; Want = "has no 'Blue Onyx Prism stop wait" },
    @{ What = "counted it and waited"; Lines = @(Wait-Line 1 $t.AddSeconds(-1)); End = $ended; Want = $null },
    @{ What = "it ended before the list"; Lines = @(Wait-Line 0 $t.AddSeconds(1)); End = $ended; Want = $null },
    @{ What = "it ended after a list that missed it"; Lines = @(Wait-Line 0 $t.AddSeconds(-1)); End = $ended; Want = "the wait did not see it" },
    @{ What = "it ended after msiexec returned"; Lines = @(Wait-Line 1 $t.AddSeconds(-1)); End = $late; Want = "ended after msiexec /x returned" },
    @{ What = "the wait gave up"; Lines = @(Wait-Line 1 $t.AddSeconds(-1) 1); End = $ended; Want = "gave up" },
    @{ What = "no process before /x"; Lines = @(Wait-Line 0 $t.AddSeconds(-1)); End = $nothing; Want = $null },
    @{ What = "the deadline line only"; Lines = @("WixQuietExec:  Blue Onyx Prism stop wait: no answer within 90 s (the process list or the wait hung)"); End = $nothing; Want = "has no 'Blue Onyx Prism stop wait" }
)
foreach ($c in $cases) {
    Write-Log $c.Lines
    $r = Get-BopUninstallWait $log $c.End
    if ($null -eq $c.Want) {
        if ($r.Problem -or -not $r.Line) { throw "$($c.What): expected no problem, got '$($r.Problem)'" }
    } elseif (-not $r.Problem -or -not $r.Problem.Contains($c.Want)) {
        throw "$($c.What): expected a problem with '$($c.Want)', got '$($r.Problem)'"
    }
}
Write-Host "ok: Get-BopUninstallWait passes a wait that counted or outlived the process, and nothing else"
Wait-NoStandIn "the end"
Write-Host "all ok"
