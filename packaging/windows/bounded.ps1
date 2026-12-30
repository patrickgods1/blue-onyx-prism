<#
.SYNOPSIS
    Helpers of the Windows installer tests (smoke-test.ps1, upgrade-test.ps1, diagnose.ps1),
    dot-sourced: external programs run with a time limit, and what the machine looks like when one
    hangs or a check fails.
.DESCRIPTION
    Every program these tests start goes through Invoke-Bounded: stdin closed (nothing waits on the
    runner's console), a limit in seconds, and on a hang the diagnostics, then the program and every
    process it started are ended through its Job object and the caller fails naming it.
    `Start-Process -Wait` is not used: it has no limit, and PowerShell 7 waits there for every
    descendant of the process too. Nothing here ends a process by its id: Windows gives the id of a
    process that ended to the next one, which could be any process, the runner's own included.
#>

# Win32 handles the tests hold (C# 5: Windows PowerShell 5.1 compiles it too).
# BopJob: a Job object. Every process a process in a job starts is in that job too (nothing here
# asks to break away), so ending the job (TerminateJobObject) ends a program with everything it
# started, also a process whose parent already ended, which taskkill /T (by parent ids) misses.
# A kill-on-close job ends its processes when its last handle closes, also when its holder is
# killed.
# BopProcess: a process opened only to wait for it and read its times (SYNCHRONIZE and
# PROCESS_QUERY_LIMITED_INFORMATION); while it is held, Windows gives its id to no other process.
# Whether an administrator may open the service's process so (as LocalService or as its virtual
# account) is up to that process's DACL (from its account's token), not something these tests can
# assume: Get-ServiceProcess fails loudly when the open is refused, so a run where it is shows that
# it is allowed.
# The kill-on-close job this process entered (Enter-BopJob), set once; read under StrictMode by
# every test that dot-sources this file, so it exists from here on (a second dot-source keeps it).
if (-not (Get-Variable -Name BopSelfJob -Scope Script -ErrorAction SilentlyContinue)) { $script:BopSelfJob = $null }

if (-not ('BopJob' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public sealed class BopJob : IDisposable {
    [StructLayout(LayoutKind.Sequential)]
    struct BasicLimits {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct IoCounters {
        public ulong ReadOperations, WriteOperations, OtherOperations, ReadBytes, WriteBytes, OtherBytes;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct ExtendedLimits {
        public BasicLimits Basic;
        public IoCounters Io;
        public UIntPtr ProcessMemoryLimit;
        public UIntPtr JobMemoryLimit;
        public UIntPtr PeakProcessMemoryUsed;
        public UIntPtr PeakJobMemoryUsed;
    }
    const int JobObjectExtendedLimitInformation = 9;
    const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;

    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern IntPtr CreateJobObjectW(IntPtr attributes, string name);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool SetInformationJobObject(IntPtr job, int infoClass, ref ExtendedLimits info, uint length);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool TerminateJobObject(IntPtr job, uint exitCode);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr handle);
    [DllImport("kernel32.dll")]
    static extern IntPtr GetCurrentProcess();

    IntPtr handle;

    public BopJob(bool killOnClose) {
        handle = CreateJobObjectW(IntPtr.Zero, null);
        if (handle == IntPtr.Zero) throw new Win32Exception();
        if (killOnClose) {
            ExtendedLimits info = new ExtendedLimits();
            info.Basic.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (!SetInformationJobObject(handle, JobObjectExtendedLimitInformation, ref info, (uint)Marshal.SizeOf(typeof(ExtendedLimits)))) {
                int error = Marshal.GetLastWin32Error();
                CloseHandle(handle);
                handle = IntPtr.Zero;
                throw new Win32Exception(error);
            }
        }
    }

    // Throws when Windows refuses (a process already in a job that cannot hold a nested one).
    public void Add(IntPtr process) {
        if (!AssignProcessToJobObject(handle, process)) throw new Win32Exception();
    }

    public void AddThisProcess() { Add(GetCurrentProcess()); }

    public void Terminate(uint exitCode) {
        if (!TerminateJobObject(handle, exitCode)) throw new Win32Exception();
    }

    public void Dispose() {
        if (handle != IntPtr.Zero) { CloseHandle(handle); handle = IntPtr.Zero; }
    }
}

public sealed class BopProcess : IDisposable {
    const uint SYNCHRONIZE = 0x00100000;
    const uint PROCESS_QUERY_LIMITED_INFORMATION = 0x1000;

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern IntPtr OpenProcess(uint access, bool inherit, int processId);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern uint WaitForSingleObject(IntPtr handle, uint milliseconds);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetProcessTimes(IntPtr process, out long creation, out long exit, out long kernel, out long user);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr handle);

    IntPtr handle;
    public readonly int Id;
    public readonly DateTime StartTimeUtc;

    BopProcess(IntPtr handle, int id) {
        this.handle = handle;
        Id = id;
        long creation, exit, kernel, user;
        StartTimeUtc = GetProcessTimes(handle, out creation, out exit, out kernel, out user) ? DateTime.FromFileTimeUtc(creation) : DateTime.MinValue;
    }

    // Null when no process has that id, or it cannot be opened; LastOpenError then holds the
    // Win32 error (87, ERROR_INVALID_PARAMETER: no process has that id; 5: access denied).
    [ThreadStatic] public static int LastOpenError;

    public static BopProcess Open(int processId) {
        IntPtr h = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, false, processId);
        LastOpenError = h == IntPtr.Zero ? Marshal.GetLastWin32Error() : 0;
        return h == IntPtr.Zero ? null : new BopProcess(h, processId);
    }

    public bool WaitExit(int milliseconds) { return WaitForSingleObject(handle, (uint)milliseconds) == 0; }

    public bool HasExited { get { return WaitExit(0); } }

    // When it ended (UTC); DateTime.MinValue while it runs.
    public DateTime ExitTimeUtc {
        get {
            long creation, exit, kernel, user;
            if (!HasExited || !GetProcessTimes(handle, out creation, out exit, out kernel, out user)) return DateTime.MinValue;
            return DateTime.FromFileTimeUtc(exit);
        }
    }

    public void Dispose() {
        if (handle != IntPtr.Zero) { CloseHandle(handle); handle = IntPtr.Zero; }
    }
}
'@
}

# Puts this PowerShell process in a kill-on-close job held by it alone, never closed: when it ends,
# also killed from outside (smoke-test-installers.sh past its deadline), Windows ends every process
# it started and the ones those started (junction racers, an msiexec client, icacls), wherever
# their parents went. Not the service (the Service Control Manager starts it) nor Windows
# Installer's own processes. A job Windows refuses (a job around this process that cannot nest
# one) is a warning: the processes then end only by their own limits.
function Enter-BopJob {
    if ($script:BopSelfJob) { return }
    try {
        $job = [BopJob]::new($true)
        $job.AddThisProcess()
        $script:BopSelfJob = $job
    } catch {
        Write-Host "::warning::could not put this test in a kill-on-close job ($($_.Exception.Message)): a process it started outlives it when it is killed"
    }
}

# One command line of $Arguments, each quoted as CommandLineToArgvW (and msiexec) reads it back.
# (ProcessStartInfo.ArgumentList would do it, but only from .NET Core 2.1, PowerShell 6.1.)
function Join-CommandLine([string[]]$Arguments) {
    $parts = foreach ($a in $Arguments) {
        if ($a -ne "" -and $a -notmatch '[\s"]') { $a; continue }
        # Backslashes before a quote, and at the end (before the closing quote), are doubled.
        $q = [regex]::Replace($a, '(\\*)"', { param($m) $m.Groups[1].Value * 2 + '\"' })
        $q = [regex]::Replace($q, '(\\+)$', { param($m) $m.Groups[1].Value * 2 })
        '"' + $q + '"'
    }
    return ($parts -join " ")
}

# Run $File with $Arguments (each one argument, quoted as needed) for at most $Seconds. Returns
# ExitCode (null after a hang), TimedOut, and with -Capture the Output (stdout) and Errors (stderr)
# lines. A program still running at the limit gets Show-Diagnostics (unless -NoDiagnostics), then
# is killed with its process tree.
function Invoke-Bounded {
    param(
        [Parameter(Mandatory)][string]$What,
        [Parameter(Mandatory)][string]$File,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory)][int]$Seconds,
        [string[]]$Logs = @(),
        [switch]$Capture,
        [switch]$NoDiagnostics
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo $File
    $psi.Arguments = Join-CommandLine $Arguments
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = [bool]$Capture
    $psi.RedirectStandardError = [bool]$Capture
    $started = Get-Date
    # Its own job, so a hang ends what it started too. A process it starts before the assignment
    # (its first instant) is outside that job; the programs run here start none that early.
    $job = [BopJob]::new($false)
    $p = [System.Diagnostics.Process]::Start($psi)
    $inJob = $true
    try { $job.Add($p.Handle) } catch {
        $inJob = $false
        Write-Host "$What (pid $($p.Id)) is in no job of its own ($($_.Exception.Message)): a hang ends only that program"
    }
    $p.StandardInput.Close()
    $outTask = $null
    $errTask = $null
    if ($Capture) {
        $outTask = $p.StandardOutput.ReadToEndAsync()
        $errTask = $p.StandardError.ReadToEndAsync()
    }
    $timedOut = -not $p.WaitForExit($Seconds * 1000)
    if ($timedOut) {
        Write-Host "HUNG: $What is still running after $Seconds s (pid $($p.Id), started $($started.ToString('o')))."
        if (-not $NoDiagnostics) { Show-Diagnostics -Logs $Logs }
        Write-Host "Ending $What (pid $($p.Id)) and every process it started (its job)."
        Stop-BopJob $job $p $inJob
    }
    $job.Dispose()
    # A grandchild that inherited the pipes keeps them open after the program exits: never wait for
    # their end without a limit.
    $out = @()
    $err = @()
    if ($Capture) {
        if ($outTask.Wait(10000)) { $out = @($outTask.Result -split "`r?`n" | Where-Object { $_ -ne "" }) }
        if ($errTask.Wait(10000)) { $err = @($errTask.Result -split "`r?`n" | Where-Object { $_ -ne "" }) }
    }
    [pscustomobject]@{
        ExitCode = $(if ($timedOut) { $null } else { $p.ExitCode })
        TimedOut = $timedOut
        Output   = $out
        Errors   = $err
    }
}

# End $Process and every process in its job $Job ($InJob false: the program alone), within half
# a minute whatever happens. By handles only, never by a process id.
function Stop-BopJob([BopJob]$Job, [System.Diagnostics.Process]$Process, [bool]$InJob) {
    if ($InJob) {
        try { $Job.Terminate(1) } catch { Write-Host "could not end the job of pid $($Process.Id): $($_.Exception.Message)" }
    }
    if (-not $Process.WaitForExit(15000)) {
        try { $Process.Kill() } catch { Write-Host "could not kill pid $($Process.Id): $($_.Exception.Message)" }
        $null = $Process.WaitForExit(15000)
    }
}

# The service's running process, opened (BopProcess) before a stop or an uninstall: afterwards
# Win32_Service has no id for it. Null when the service is not there or not running, or its
# process ended before the open. Throws when the open is refused for any other reason (access
# denied, say): returning null then would let every wait on it pass without waiting.
function Get-ServiceProcess([string]$Service) {
    $svc = Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30
    if (-not $svc -or -not $svc.ProcessId) { return $null }
    $id = [int]$svc.ProcessId
    $proc = [BopProcess]::Open($id)
    if (-not $proc) {
        $err = [BopProcess]::LastOpenError
        # 87 (ERROR_INVALID_PARAMETER): no process has that id any more, it ended after the query.
        if ($err -eq 87) { return $null }
        throw "the service $Service names process $id, which could not be opened to wait for it (Win32 error ${err}: $((New-Object System.ComponentModel.Win32Exception $err).Message)); without it no wait on the service's process would be measured"
    }
    # The id read before the open could have gone to another process since; while the service
    # still names it, the process held is the service's.
    $again = Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30
    if (-not $again -or [int]$again.ProcessId -ne $id) { $proc.Dispose(); return $null }
    return $proc
}

# After a stop or an uninstall that returned at $Since: wait at most $Seconds for $Proc (from
# Get-ServiceProcess before it; null: none was running) to end. Returns Ended and Text, a line
# saying when it ended, measured from $Since (before it: while the stop or uninstall still ran),
# HadProcess, ExitUtc (when it ended; MinValue: none or still running) and EndedAfter (it ended,
# or still runs, after $Since).
# A process the stop or uninstall left running is what took hosted runners down when the next
# install replaced the files under it.
function Wait-ServiceProcessEnd([BopProcess]$Proc, [string]$What, [datetime]$Since, [int]$Seconds = 60) {
    if ($null -eq $Proc) {
        return [pscustomobject]@{ Ended = $true; Text = "${What}: no service process was running before it"; HadProcess = $false; ExitUtc = [datetime]::MinValue; EndedAfter = $false }
    }
    try {
        $ended = $Proc.WaitExit($Seconds * 1000)
        if (-not $ended) {
            return [pscustomobject]@{ Ended = $false; Text = "${What}: the service's process $($Proc.Id) still runs $Seconds s after it returned"; HadProcess = $true; ExitUtc = [datetime]::MinValue; EndedAfter = $true }
        }
        $exit = $Proc.ExitTimeUtc
        $at = ($exit - $Since.ToUniversalTime()).TotalSeconds
        $inv = [System.Globalization.CultureInfo]::InvariantCulture
        $when = if ($at -le 0) { (-$at).ToString("0.00", $inv) + " s before it returned" } else { $at.ToString("0.00", $inv) + " s after it returned" }
        return [pscustomobject]@{ Ended = $true; Text = "${What}: the service's process $($Proc.Id) ended $when"; HadProcess = $true; ExitUtc = $exit; EndedAfter = ($at -gt 0) }
    } finally {
        $Proc.Dispose()
    }
}

# What an uninstall's log ($Log) says about the MSI's own wait (BopWaitServiceExitOnRemove,
# main.wxs), held against the service's process seen before msiexec /x ($End: what
# Wait-ServiceProcessEnd said about it, with $Since the time msiexec returned). Returns Line (the
# wait's output line, or null) and Problem (null when all holds): the line is there and says
# "0 still running"; a process that ran before /x ended before msiexec returned, and either the
# line counted it (the MSI waited for it) or it had ended by the time the line's list was made
# ("listed <UTC time>" in the line): a process that ended later and was not counted was not the
# account's the line looks for. The command line the log also holds ("... stop wait: ' + $p.Count
# ...") never matches.
function Get-BopUninstallWait([string]$Log, $End) {
    $m = @(Select-String -LiteralPath $Log -Pattern 'Blue Onyx Prism stop wait: (\d+) process\(es\) .*?\(listed (\S+)\), (\d+) still running after')
    $no = "the log has no 'Blue Onyx Prism stop wait: <n> process(es) ... (listed <time>), <n> still running' line (BopWaitServiceExitOnRemove did not run, failed or passed its deadline)"
    if ($m.Count -eq 0) { return [pscustomobject]@{ Line = $null; Problem = $no } }
    $line = $m[0].Line.Trim()
    $g = $m[0].Matches[0].Groups
    $seen = [int]$g[1].Value
    $listed = [datetime]::Parse($g[2].Value, [System.Globalization.CultureInfo]::InvariantCulture, [System.Globalization.DateTimeStyles]::RoundtripKind).ToUniversalTime()
    $problem = $null
    if ([int]$g[3].Value -ne 0) {
        $problem = "the MSI's wait gave up with a process of the service still running: $line"
    } elseif ($End.HadProcess -and $End.EndedAfter) {
        $problem = "the service's process ended after msiexec /x returned, so its files went while it ran ($($End.Text)): $line"
    } elseif ($End.HadProcess -and $seen -eq 0 -and $End.ExitUtc -gt $listed) {
        $problem = "the service's process ended at $($End.ExitUtc.ToString('o')), after the MSI's wait listed none at $($listed.ToString('o')): the wait did not see it ($line)"
    }
    return [pscustomobject]@{ Line = $line; Problem = $problem }
}

# What is wrong with the firewall rules of an install, '' when nothing is: exactly the two rules
# for these ports (a rule left from another port counts as wrong), each for its TCP port and for
# the service's exe $Program only. Windows may keep the program's path with a variable in it.
function Get-BopFirewallProblem([int]$HttpPort, [int]$HttpsPort, [string]$Program) {
    $want = @{ "Blue Onyx Prism ($HttpPort)" = "$HttpPort"; "Blue Onyx Prism HTTPS ($HttpsPort)" = "$HttpsPort" }
    $rules = @(Get-NetFirewallRule -DisplayName 'Blue Onyx Prism*' -ErrorAction SilentlyContinue)
    $have = @($rules | ForEach-Object { $_.DisplayName } | Sort-Object) -join ', '
    $expect = @($want.Keys | Sort-Object) -join ', '
    if ($have -cne $expect) { return "the firewall rules are '$have', expected '$expect'" }
    foreach ($rule in $rules) {
        $name = $rule.DisplayName
        $filter = $rule | Get-NetFirewallPortFilter
        $port = @($filter.LocalPort) -join ','
        if ($filter.Protocol -ne 'TCP' -or $port -ne $want[$name]) { return "the firewall rule '$name' is for $($filter.Protocol) port '$port'" }
        $app = [Environment]::ExpandEnvironmentVariables([string]($rule | Get-NetFirewallApplicationFilter).Program)
        if ($app -ine $Program) { return "the firewall rule '$name' is for the program '$app', expected '$Program'" }
    }
    return ''
}

# Stop-Service, then wait (at most 60 s) for its process to end. Returns Wait-ServiceProcessEnd's
# answer; the caller prints Text as a notice and fails when Ended is false.
function Stop-ServiceAndWait([string]$Service, [string]$What) {
    $proc = Get-ServiceProcess $Service
    Stop-Service $Service
    return Wait-ServiceProcessEnd $proc $What (Get-Date)
}

# What msiexec's exit code means, for a failure message.
function Get-MsiexecMeaning([int]$Code) {
    switch ($Code) {
        1602 { return "cancelled" }
        1603 { return "fatal error during installation (the log says which action failed)" }
        1618 { return "another installation is in progress (Windows Installer busy)" }
        1619 { return "the package could not be opened" }
        1638 { return "another version of this product is installed" }
        3010 { return "success, a restart held back (a file was in use)" }
        default { return "" }
    }
}

# The last $Lines lines of $Path, if it exists.
function Show-FileTail([string]$Path, [int]$Lines = 80) {
    if ($Path -and (Test-Path -LiteralPath $Path)) {
        Write-Host "---- tail of $Path ----"
        Get-Content -LiteralPath $Path -Tail $Lines -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
        Write-Host "---- end ----"
    }
}

# The state of the machine for a hang or a failed check: the service, Windows Installer (and
# whether an installation holds its mutex), the processes that matter and the busiest ones, free
# memory, who holds the service's ports, the tails of $Logs and of the service's newest log file,
# and recent Application / System events. Every part is bounded and none can fail the caller.
function Show-Diagnostics {
    param(
        [string[]]$Logs = @(),
        [string]$Service = "BlueOnyxPrismService",
        [int[]]$Ports = @(32168, 32169),
        [string]$DataDir = (Join-Path $env:ProgramData "BlueOnyxPrism")
    )
    $was = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        Write-Host "==== diagnostics $(Get-Date -Format o) ===="
        foreach ($svc in @($Service, "msiserver")) {
            $r = Invoke-Bounded -What "sc queryex $svc" -File "sc.exe" -Arguments @("queryex", $svc) -Seconds 20 -Capture -NoDiagnostics
            Write-Host "-- sc queryex $svc --"
            ($r.Output + $r.Errors) | ForEach-Object { Write-Host $_ }
        }
        $mutex = $null
        if ([System.Threading.Mutex]::TryOpenExisting("Global\_MSIExecute", [ref]$mutex)) {
            Write-Host "Windows Installer: an installation is in progress (Global\_MSIExecute exists)."
            $mutex.Dispose()
        } else {
            Write-Host "Windows Installer: no installation in progress."
        }
        # CPU and start time of a protected process cannot be read: -1 / "?" (the CPU property would
        # throw under StrictMode).
        $rows = @(Get-Process -ErrorAction SilentlyContinue | ForEach-Object {
                $cpu = -1
                $start = "?"
                try { $cpu = [int]$_.TotalProcessorTime.TotalSeconds } catch { $cpu = -1 }
                try { $start = $_.StartTime.ToString("HH:mm:ss") } catch { $start = "?" }
                [pscustomobject]@{ Id = $_.Id; Name = $_.ProcessName; "CPU s" = $cpu; "WS MB" = [int]($_.WorkingSet64 / 1MB); Started = $start }
            })
        Write-Host "-- processes that matter --"
        $rows | Where-Object { $_.Name -match '^(msiexec|blue-onyx-prism|sc|icacls|cmd|curl|pwsh|powershell|Runner\.)' } |
            Sort-Object Name, Id | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        Write-Host "-- busiest processes --"
        $rows | Sort-Object "CPU s" -Descending | Select-Object -First 10 | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        Write-Host "-- largest processes --"
        $rows | Sort-Object "WS MB" -Descending | Select-Object -First 10 | Format-Table -AutoSize | Out-String -Width 200 | Write-Host
        try {
            $os = Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 20 -ErrorAction Stop
            Write-Host ("Memory: {0:N0} MB free of {1:N0} MB; commit {2:N0} MB free of {3:N0} MB." -f ($os.FreePhysicalMemory / 1KB), ($os.TotalVisibleMemorySize / 1KB), ($os.FreeVirtualMemory / 1KB), ($os.TotalVirtualMemorySize / 1KB))
        } catch {
            Write-Host "Memory: not read ($($_.Exception.Message))."
        }
        $r = Invoke-Bounded -What "netstat -ano" -File "netstat.exe" -Arguments @("-ano", "-p", "TCP") -Seconds 30 -Capture -NoDiagnostics
        $pattern = ($Ports | ForEach-Object { ":$_\s" }) -join "|"
        Write-Host "-- TCP sockets on ports $($Ports -join ', ') (last column: pid) --"
        $r.Output | Where-Object { $_ -match $pattern } | ForEach-Object { Write-Host $_ }
        foreach ($l in $Logs) { Show-FileTail $l 80 }
        $logDir = Join-Path $DataDir "logs"
        if (Test-Path -LiteralPath $logDir) {
            $newest = Get-ChildItem -LiteralPath $logDir -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
            if ($newest) { Show-FileTail $newest.FullName 60 }
        }
        Write-Host "-- recent Application events (MsiInstaller, BlueOnyxPrism) --"
        Get-WinEvent -FilterHashtable @{ LogName = "Application"; ProviderName = @("MsiInstaller", "BlueOnyxPrism") } -MaxEvents 20 -ErrorAction SilentlyContinue |
            ForEach-Object { Write-Host "[$($_.ProviderName)] $($_.TimeCreated) $($_.Message)" }
        Write-Host "-- recent Service Control Manager events --"
        Get-WinEvent -FilterHashtable @{ LogName = "System"; ProviderName = "Service Control Manager" } -MaxEvents 10 -ErrorAction SilentlyContinue |
            ForEach-Object { Write-Host "[scm] $($_.TimeCreated) $($_.Message)" }
        Write-Host "==== end of diagnostics ===="
    } catch {
        Write-Host "diagnostics stopped: $($_.Exception.Message)"
    } finally {
        $ErrorActionPreference = $was
    }
}
