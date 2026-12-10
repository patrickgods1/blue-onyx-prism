<#
    DIAGNOSTIC (S1d, draft PR never merged): reports the Windows installer job's state as a commit
    status every few seconds while it changes, so a runner that is lost (no log kept) still shows
    what it was doing. Started detached (WMI) by the workflow; stops when -Stop exists or after
    -Minutes. Posts only on a change, at most every -Every seconds, and a keepalive every 60 s:
    GITHUB_TOKEN allows about 1000 API calls an hour and a context 1000 statuses.
#>
param(
    [Parameter(Mandatory)][string]$Repo,
    [Parameter(Mandatory)][string]$Sha,
    [Parameter(Mandatory)][string]$Context,
    [Parameter(Mandatory)][string]$LogDir,
    [Parameter(Mandatory)][string]$Stop,
    [Parameter(Mandatory)][string]$Gh,
    # A file holding the job's token: a process started through WMI gets none of the step's
    # environment. Deleted once read.
    [Parameter(Mandatory)][string]$TokenFile,
    [int]$Every = 12,
    [int]$Minutes = 100
)
$ErrorActionPreference = 'Continue'
$env:GH_TOKEN = (Get-Content -LiteralPath $TokenFile -Raw).Trim()
Remove-Item -LiteralPath $TokenFile -Force
$out = Join-Path $LogDir 'heartbeat.log'
function Post([string]$Text, [string]$State = 'pending') {
    $t = if ($Text.Length -gt 138) { $Text.Substring(0, 138) } else { $Text }
    Add-Content -LiteralPath $out -Value "$(Get-Date -Format o) $t"
    & $Gh api "repos/$Repo/statuses/$Sha" -f state=$State -f context=$Context -f description=$t 2>&1 | Out-Null
}
function Get-State {
    $phase = ''
    $smoke = Get-ChildItem -Path (Join-Path $LogDir 'smoke-*.log') -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($smoke) {
        $line = Get-Content -LiteralPath $smoke.FullName -Tail 200 -ErrorAction SilentlyContinue | Where-Object { $_ -match '::notice::smoke' } | Select-Object -Last 1
        if ($line) { $phase = ($line -replace '^.*::notice::smoke ', '') }
    }
    $action = ''
    $msi = Get-ChildItem -Path (Join-Path $LogDir 'msi-*.log') -File -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($msi) {
        try {
            $fs = [System.IO.File]::Open($msi.FullName, 'Open', 'Read', 'ReadWrite')
            $len = $fs.Length; $take = [Math]::Min($len, 32768); [void]$fs.Seek($len - $take, 'Begin')
            $buf = New-Object byte[] $take; [void]$fs.Read($buf, 0, $take); $fs.Close()
            $text = [System.Text.Encoding]::Unicode.GetString($buf)
            if ($text -notmatch 'Action') { $text = [System.Text.Encoding]::UTF8.GetString($buf) }
            $hits = [regex]::Matches($text, 'Action (start|ended) [0-9:]+: [A-Za-z0-9_]+')
            if ($hits.Count -gt 0) { $action = "$($msi.BaseName -replace '^msi-', ''):" + ($hits[$hits.Count - 1].Value -replace 'Action (start|ended) [0-9:]+: ', '$1 ' -replace '^start ', '>' -replace '^ended ', '<') }
        } catch { $action = 'log?' }
    }
    $svc = Get-CimInstance Win32_Service -Filter "Name='BlueOnyxPrismService'" -OperationTimeoutSec 10 -ErrorAction SilentlyContinue
    $svcText = if ($svc) { "$($svc.State)#$($svc.ProcessId)" } else { 'none' }
    $procs = @(Get-CimInstance Win32_Process -Filter "Name='blue-onyx-prism-service.exe'" -OperationTimeoutSec 10 -ErrorAction SilentlyContinue | ForEach-Object {
            $sid = (Invoke-CimMethod -InputObject $_ -MethodName GetOwnerSid -ErrorAction SilentlyContinue).Sid
            $age = [int]((Get-Date) - $_.CreationDate).TotalSeconds
            "$($_.ProcessId)/$($sid -replace '^S-1-5-', '')/${age}s"
        })
    $msiexec = @(Get-Process -Name msiexec -ErrorAction SilentlyContinue).Count
    $os = Get-CimInstance Win32_OperatingSystem -OperationTimeoutSec 10 -ErrorAction SilentlyContinue
    $free = if ($os) { [int]($os.FreePhysicalMemory / 1KB) } else { -1 }
    return "$phase | $action | svc=$svcText p=$($procs -join ',') mx=$msiexec free=${free}M"
}
$end = (Get-Date).AddMinutes($Minutes)
$last = ''
$lastPost = [datetime]::MinValue
Post "$(Get-Date -Format HH:mm:ss) heartbeat started"
$lastPost = Get-Date
while ((Get-Date) -lt $end -and -not (Test-Path -LiteralPath $Stop)) {
    Start-Sleep -Seconds 2
    $state = try { Get-State } catch { "state? $($_.Exception.Message)" }
    $since = ((Get-Date) - $lastPost).TotalSeconds
    if (($state -ne $last -and $since -ge $Every) -or $since -ge 60) {
        Post "$(Get-Date -Format HH:mm:ss) $state"
        $last = $state
        $lastPost = Get-Date
    }
}
$final = if (Test-Path -LiteralPath $Stop) { Get-Content -LiteralPath $Stop -Raw } else { 'heartbeat timed out' }
Post "$(Get-Date -Format HH:mm:ss) $($final.Trim())" $(if ($final -match 'success') { 'success' } else { 'failure' })
