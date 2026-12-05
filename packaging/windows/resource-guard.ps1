<#
.SYNOPSIS
    DIAGNOSTIC, temporary (S1b, PR #261): samples the machine every second while a smoke-test
    round runs, and stops what is about to take the machine down.
.DESCRIPTION
    A repair (/fa) of this branch's MSI with the service running has ended the hosted runner
    ("lost communication", no log) every time. This writes one line a second to -Log: free memory
    and commit, free space on C: and D:, the process and handle counts, the top processes by
    private memory and by CPU since the last line, and every 5 s whether api.github.com:443
    answers. Past a limit (C: under 3 GB free, commit under 1.5 GB free, physical memory under
    400 MB free, more than 1500 processes) it writes TRIPPED with the details, kills the service
    process and the largest process that is not a system one, and keeps sampling; the smoke test
    prints the log after the round. Ends when -Stop exists or after -Seconds.
#>
param(
    [Parameter(Mandatory)][string]$Log,
    [Parameter(Mandatory)][string]$Stop,
    [int]$Seconds = 1200
)
$ErrorActionPreference = 'Continue'
$critical = 'System', 'Idle', 'smss', 'csrss', 'wininit', 'winlogon', 'services', 'lsass', 'svchost', 'Registry', 'MemCompression', 'Runner.Listener', 'Runner.Worker', 'dwm', 'fontdrvhost'
$end = (Get-Date).AddSeconds($Seconds)
$lastCpu = @{}
$tick = 0
function Out-Line([string]$Text) { Add-Content -LiteralPath $Log -Value "$(Get-Date -Format 'HH:mm:ss.fff') $Text" }
Out-Line "guard started (pid $PID)"
while ((Get-Date) -lt $end -and -not (Test-Path -LiteralPath $Stop)) {
    try {
        $os = Get-CimInstance Win32_OperatingSystem
        $freeMb = [int]($os.FreePhysicalMemory / 1024)
        $commitMb = [int]($os.FreeVirtualMemory / 1024)
        $c = [System.IO.DriveInfo]::new('C')
        $cGb = [math]::Round($c.AvailableFreeSpace / 1GB, 1)
        $dGb = try { [math]::Round([System.IO.DriveInfo]::new('D').AvailableFreeSpace / 1GB, 1) } catch { -1 }
        $procs = @(Get-Process)
        $handles = ($procs | Measure-Object -Property HandleCount -Sum).Sum
        $byMem = $procs | Sort-Object PrivateMemorySize64 -Descending | Select-Object -First 4 |
            ForEach-Object { "$($_.ProcessName)#$($_.Id)=$([int]($_.PrivateMemorySize64 / 1MB))M" }
        $cpu = @{}
        $deltas = foreach ($p in $procs) {
            $t = try { $p.TotalProcessorTime.TotalMilliseconds } catch { 0 }
            $cpu[$p.Id] = $t
            if ($lastCpu.ContainsKey($p.Id)) { [pscustomobject]@{ P = $p; D = $t - $lastCpu[$p.Id] } }
        }
        $lastCpu = $cpu
        $byCpu = $deltas | Sort-Object D -Descending | Select-Object -First 3 |
            ForEach-Object { "$($_.P.ProcessName)#$($_.P.Id)=$([int]$_.D)ms" }
        $net = ''
        if ($tick % 5 -eq 0) {
            $tcp = [System.Net.Sockets.TcpClient]::new()
            try {
                $ok = $tcp.ConnectAsync('api.github.com', 443).Wait(2000)
                $net = if ($ok) { ' net=ok' } else { ' net=TIMEOUT' }
            } catch {
                $net = " net=ERR($($_.Exception.InnerException.Message))"
            } finally {
                $tcp.Dispose()
            }
        }
        $svc = Get-CimInstance Win32_Service -Filter "Name='BlueOnyxPrismService'" -ErrorAction SilentlyContinue
        $svcText = if ($svc) { "$($svc.State)#$($svc.ProcessId)" } else { 'none' }
        Out-Line "free=${freeMb}M commit=${commitMb}M C=${cGb}G D=${dGb}G procs=$($procs.Count) handles=$handles svc=$svcText$net mem=[$($byMem -join ' ')] cpu=[$($byCpu -join ' ')]"
        $why = @()
        if ($cGb -lt 3) { $why += "C: has $cGb GB free" }
        if ($commitMb -lt 1536) { $why += "$commitMb MB of commit left" }
        if ($freeMb -lt 400) { $why += "$freeMb MB of memory free" }
        if ($procs.Count -gt 1500) { $why += "$($procs.Count) processes" }
        if ($why.Count -gt 0) {
            Out-Line "TRIPPED: $($why -join '; ')"
            $byName = $procs | Group-Object ProcessName | Sort-Object Count -Descending | Select-Object -First 6 | ForEach-Object { "$($_.Name)x$($_.Count)" }
            Out-Line "  most processes by name: $($byName -join ' ')"
            if ($svc -and $svc.ProcessId) {
                Stop-Process -Id $svc.ProcessId -Force -ErrorAction SilentlyContinue
                Out-Line "  killed the service process $($svc.ProcessId)"
            }
            $big = $procs | Where-Object { $critical -notcontains $_.ProcessName -and $_.Id -ne $PID } |
                Sort-Object PrivateMemorySize64 -Descending | Select-Object -First 1
            if ($big) {
                Out-Line "  killing $($big.ProcessName)#$($big.Id) ($([int]($big.PrivateMemorySize64 / 1MB)) MB, $($big.Path))"
                Stop-Process -Id $big.Id -Force -ErrorAction SilentlyContinue
            }
            if ($procs.Count -gt 1500) {
                $top = ($procs | Group-Object ProcessName | Sort-Object Count -Descending | Select-Object -First 1).Name
                if ($critical -notcontains $top) {
                    Out-Line "  killing every $top"
                    Get-Process -Name $top -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
                }
            }
        }
    } catch {
        Out-Line "sample failed: $($_.Exception.Message)"
    }
    $tick++
    Start-Sleep -Milliseconds 1000
}
Out-Line 'guard ended'
