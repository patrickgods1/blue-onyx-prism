<#
.SYNOPSIS
    Smoke-test helper (CI only): an account without administrator rights that keeps trying to turn
    a folder into a junction, the attack on a data folder that exists for a moment with
    ProgramData's inherited permissions (any user may make an empty folder a junction when an
    entry gives it write-data or write-attributes on it; no privilege is needed).
.DESCRIPTION
    Dot-sourced (no -RacerPath): defines Invoke-AsNonAdmin (one cmd.exe command line with that token,
    which the smoke test uses to plant data folders the way another user could) and
    Start-JunctionRacer, which starts this script again in a
    process whose token is the caller's with Administrators made deny-only, every privilege but
    SeChangeNotify removed and Medium integrity: what is left are the groups every local user has
    (Everyone, Users, Authenticated Users, ...) and the caller's own account, which no entry under
    ProgramData names (making that deny-only too leaves the child unable to open its window
    station: it dies with STATUS_DLL_INIT_FAILED). An elevated caller needs no extra privilege for
    that (CreateProcessAsUser takes a restricted copy of its own token).

    Run with -RacerPath: waits for it to exist (it never makes it: a new junction in its place would
    be refused by the check for that, which the other smoke-test cases cover), then tries
    FSCTL_SET_REPARSE_POINT (a mount point to -RacerTarget) on it as fast as it can, through a handle
    opened for write-attributes or for write-data, until it succeeds, -RacerStop appears or
    -RacerSeconds pass. Writes the outcome to -RacerLog: "converted" or not, how many tries met the folder
    empty, and the Win32 error of each kind (5 access denied, 145 not empty, ...). -RacerReady is made
    when the loop starts.

    With -RacerFlip (the race against a delete of a folder this account may change,
    tests/it/remove_data_folder.rs and smoke-test.ps1): every empty folder named v* below
    -RacerPath (found once, before -RacerReady is made) is turned into a mount point to
    -RacerTarget, all of them, then back into a plain folder (FSCTL_DELETE_REPARSE_POINT), each
    state held for -RacerHoldMs, over and over until -RacerStop appears or -RacerSeconds pass. A
    delete that checks an entry, then opens it by path (rd /s) meets a plain folder at the check
    and the mount point at the open, and deletes the target's files; one that opens every entry
    by handle without following links never does. Writes "flipped <conversions> of <folders>" to
    -RacerLog. A -RacerTarget in \\?\Volume{...}\ form makes a mount point of a volume path.
#>
# Prefixed: a dot-sourced script's parameters land in the caller's scope.
param(
    [string]$RacerPath = '',
    [string]$RacerTarget = '',
    [string]$RacerLog = '',
    [string]$RacerStop = '',
    [string]$RacerReady = '',
    [switch]$RacerFlip,
    [double]$RacerHoldMs = 1.0,
    [int]$RacerSeconds = 300
)

$RacerSource = @'
using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;

public static class BopRacer {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern IntPtr CreateFileW(string name, uint access, uint share, IntPtr sa, uint disposition, uint flags, IntPtr template);
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool DeviceIoControl(IntPtr h, uint code, byte[] inBuf, int inSize, IntPtr outBuf, int outSize, out int returned, IntPtr overlapped);
    [DllImport("kernel32.dll")]
    static extern bool CloseHandle(IntPtr h);

    const uint FILE_WRITE_DATA = 0x2, FILE_WRITE_ATTRIBUTES = 0x100;
    const uint SHARE_ALL = 0x7, OPEN_EXISTING = 3;
    const uint BACKUP_SEMANTICS = 0x02000000, OPEN_REPARSE_POINT = 0x00200000;
    const uint FSCTL_SET_REPARSE_POINT = 0x000900A4;
    static readonly IntPtr Invalid = new IntPtr(-1);

    // A mount point (junction) reparse buffer to target (a drive path, or \\?\Volume{...}\...).
    static byte[] MountPoint(string target) {
        string nt = target.StartsWith(@"\\?\") ? @"\??\" + target.Substring(4) : @"\??\" + target;
        byte[] sub = Encoding.Unicode.GetBytes(nt);
        byte[] print = Encoding.Unicode.GetBytes(target);
        int pathLen = sub.Length + 2 + print.Length + 2;
        var b = new byte[8 + 8 + pathLen];
        BitConverter.GetBytes(0xA0000003u).CopyTo(b, 0);
        BitConverter.GetBytes((ushort)(8 + pathLen)).CopyTo(b, 4);
        BitConverter.GetBytes((ushort)0).CopyTo(b, 8);
        BitConverter.GetBytes((ushort)sub.Length).CopyTo(b, 10);
        BitConverter.GetBytes((ushort)(sub.Length + 2)).CopyTo(b, 12);
        BitConverter.GetBytes((ushort)print.Length).CopyTo(b, 14);
        sub.CopyTo(b, 16);
        print.CopyTo(b, 16 + sub.Length + 2);
        return b;
    }

    // 0 when path became a junction to target, else the Win32 error of the open or the FSCTL.
    public static int TryConvert(string path, byte[] buffer) {
        int err = 0;
        foreach (uint access in new[] { FILE_WRITE_ATTRIBUTES, FILE_WRITE_DATA }) {
            IntPtr h = CreateFileW(path, access, SHARE_ALL, IntPtr.Zero, OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT, IntPtr.Zero);
            if (h == Invalid) { err = Marshal.GetLastWin32Error(); continue; }
            int got;
            bool ok = DeviceIoControl(h, FSCTL_SET_REPARSE_POINT, buffer, buffer.Length, IntPtr.Zero, 0, out got, IntPtr.Zero);
            err = ok ? 0 : Marshal.GetLastWin32Error();
            CloseHandle(h);
            if (ok) return 0;
        }
        return err;
    }

    const uint FSCTL_DELETE_REPARSE_POINT = 0x000900AC;

    // Sets (or with del, removes) the mount point of path; true when it worked.
    static bool Reparse(string path, byte[] buffer, bool del) {
        IntPtr h = CreateFileW(path, FILE_WRITE_ATTRIBUTES, SHARE_ALL, IntPtr.Zero, OPEN_EXISTING, BACKUP_SEMANTICS | OPEN_REPARSE_POINT, IntPtr.Zero);
        if (h == Invalid) return false;
        int got;
        bool ok = DeviceIoControl(h, del ? FSCTL_DELETE_REPARSE_POINT : FSCTL_SET_REPARSE_POINT, buffer, buffer.Length, IntPtr.Zero, 0, out got, IntPtr.Zero);
        CloseHandle(h);
        return ok;
    }

    static void Hold(double ms) {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        while (sw.Elapsed.TotalMilliseconds < ms) { }
    }

    // The folders the flip mode turns: every folder named v* below root.
    public static string[] Victims(string root) {
        return Directory.GetDirectories(root, "v*", SearchOption.AllDirectories);
    }

    // Turns every folder of paths into a mount point to target and back, holdMs each, until
    // stopFile appears or seconds pass.
    public static string Flip(string[] paths, string target, string stopFile, double holdMs, int seconds) {
        byte[] set = MountPoint(target);
        byte[] del = new byte[8];
        BitConverter.GetBytes(0xA0000003u).CopyTo(del, 0);
        long flips = 0;
        DateTime end = DateTime.UtcNow.AddSeconds(seconds);
        while (DateTime.UtcNow < end && !File.Exists(stopFile)) {
            foreach (string p in paths) if (Reparse(p, set, false)) flips++;
            Hold(holdMs);
            foreach (string p in paths) Reparse(p, del, true);
            Hold(holdMs);
        }
        return "flipped " + flips + " of " + paths.Length;
    }

    public static string Race(string path, string target, string stopFile, int seconds) {
        byte[] buffer = MountPoint(target);
        var codes = new SortedDictionary<int, long>();
        long tries = 0, whileEmpty = 0;
        bool converted = false, seen = false, linked = false;
        DateTime end = DateTime.UtcNow.AddSeconds(seconds);
        while (DateTime.UtcNow < end && !File.Exists(stopFile)) {
            FileAttributes a;
            try { a = File.GetAttributes(path); } catch { System.Threading.Thread.Sleep(1); continue; }
            seen = true;
            if ((a & FileAttributes.ReparsePoint) != 0) { linked = true; break; }
            bool empty;
            try { empty = Directory.GetFileSystemEntries(path).Length == 0; } catch { empty = false; }
            int r = TryConvert(path, buffer);
            tries++;
            if (empty) whileEmpty++;
            if (r == 0) { converted = true; break; }
            long n; codes.TryGetValue(r, out n); codes[r] = n + 1;
        }
        var sb = new StringBuilder();
        sb.Append(converted ? "converted" : (linked ? "already-a-link" : "not-converted"));
        sb.Append(" seen=" + seen + " tries=" + tries + " tries-while-empty=" + whileEmpty + " errors=");
        foreach (var kv in codes) sb.Append(kv.Key + ":" + kv.Value + ",");
        return sb.ToString().TrimEnd(',');
    }
}
'@

$LauncherSource = @'
using System;
using System.Runtime.InteropServices;

public static class BopRestricted {
    [StructLayout(LayoutKind.Sequential)]
    public struct SidAndAttributes { public IntPtr Sid; public uint Attributes; }
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    struct StartupInfo {
        public int cb; public string lpReserved; public string lpDesktop; public string lpTitle;
        public int dwX; public int dwY; public int dwXSize; public int dwYSize; public int dwXCountChars;
        public int dwYCountChars; public int dwFillAttribute; public int dwFlags; public short wShowWindow;
        public short cbReserved2; public IntPtr lpReserved2; public IntPtr hStdInput; public IntPtr hStdOutput; public IntPtr hStdError;
    }
    [StructLayout(LayoutKind.Sequential)]
    struct ProcessInformation { public IntPtr hProcess; public IntPtr hThread; public int dwProcessId; public int dwThreadId; }

    [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr h);
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool ConvertStringSidToSidW(string sid, out IntPtr psid);
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool CreateRestrictedToken(IntPtr existing, uint flags, uint disableCount, SidAndAttributes[] disable,
        uint deletePrivCount, IntPtr deletePriv, uint restrictCount, IntPtr restrict, out IntPtr newToken);
    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool SetTokenInformation(IntPtr token, int infoClass, IntPtr info, int length);
    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CreateProcessAsUserW(IntPtr token, string app, string cmd, IntPtr pa, IntPtr ta, bool inherit,
        uint flags, IntPtr env, string cwd, ref StartupInfo si, out ProcessInformation pi);

    [DllImport("kernel32.dll")] static extern uint WaitForSingleObject(IntPtr h, uint ms);
    [DllImport("kernel32.dll")] static extern bool GetExitCodeProcess(IntPtr h, out uint code);
    [DllImport("kernel32.dll")] static extern bool TerminateProcess(IntPtr h, uint code);

    // Start cmd with this process's token, Administrators made deny-only, every privilege but
    // SeChangeNotify removed, at Medium integrity.
    static ProcessInformation Launch(string app, string cmd) {
        IntPtr token;
        if (!OpenProcessToken(GetCurrentProcess(), 0xF01FF, out token)) throw new System.ComponentModel.Win32Exception();
        string[] off = { "S-1-5-32-544", "S-1-5-114" };
        var disable = new SidAndAttributes[off.Length];
        for (int i = 0; i < off.Length; i++) {
            IntPtr p; if (!ConvertStringSidToSidW(off[i], out p)) throw new System.ComponentModel.Win32Exception();
            disable[i].Sid = p;
        }
        IntPtr restricted;
        if (!CreateRestrictedToken(token, 0x1 /* DISABLE_MAX_PRIVILEGE */, (uint)disable.Length, disable, 0, IntPtr.Zero, 0, IntPtr.Zero, out restricted))
            throw new System.ComponentModel.Win32Exception();
        IntPtr medium; ConvertStringSidToSidW("S-1-16-8192", out medium);
        // TOKEN_MANDATORY_LABEL { SID_AND_ATTRIBUTES { PSID Sid; DWORD Attributes; } } (16 bytes on
        // x64) followed by room for the SID it points to (a Medium label SID is 12 bytes).
        IntPtr label = Marshal.AllocHGlobal(64);
        for (int i = 0; i < 64; i += 8) Marshal.WriteInt64(label, i, 0);
        Marshal.WriteIntPtr(label, 0, medium);
        Marshal.WriteInt32(label, IntPtr.Size, 0x20); // SE_GROUP_INTEGRITY
        if (!SetTokenInformation(restricted, 25 /* TokenIntegrityLevel */, label, IntPtr.Size * 2 + 12))
            throw new System.ComponentModel.Win32Exception();
        var si = new StartupInfo(); si.cb = Marshal.SizeOf(si);
        ProcessInformation pi;
        // CREATE_NO_WINDOW
        if (!CreateProcessAsUserW(restricted, app, cmd, IntPtr.Zero, IntPtr.Zero, false, 0x08000000, IntPtr.Zero, null, ref si, out pi))
            throw new System.ComponentModel.Win32Exception();
        CloseHandle(pi.hThread); CloseHandle(restricted); CloseHandle(token);
        return pi;
    }

    // Returns the process id; the process runs on.
    public static int Start(string app, string cmd) {
        ProcessInformation pi = Launch(app, cmd);
        CloseHandle(pi.hProcess);
        return pi.dwProcessId;
    }

    // Waits up to ms; returns the exit code, or -1 when it was still running (then killed).
    public static long Run(string app, string cmd, uint ms) {
        ProcessInformation pi = Launch(app, cmd);
        try {
            if (WaitForSingleObject(pi.hProcess, ms) != 0) { TerminateProcess(pi.hProcess, 1); return -1; }
            uint code; GetExitCodeProcess(pi.hProcess, out code);
            return code;
        } finally {
            CloseHandle(pi.hProcess);
        }
    }
}
'@

# Start the racer as described above; returns its process (Id, Process) and its files. $Work: a folder this function makes
# writable for Users (the racer's script copy, its TEMP for Add-Type, its log and marker files).
# -Flip: the flip mode (see the top).
function Start-JunctionRacer([string]$Path, [string]$Target, [string]$Work, [int]$Seconds = 300, [switch]$Flip) {
    if (-not ('BopRestricted' -as [type])) { Add-Type -TypeDefinition $LauncherSource }
    New-Item -ItemType Directory -Force -Path $Work | Out-Null
    & icacls.exe $Work /grant '*S-1-5-32-545:(OI)(CI)M' /Q | Out-Null
    $copy = Join-Path $Work 'junction-racer.ps1'
    Copy-Item -LiteralPath $PSCommandPath -Destination $copy -Force
    $ps = Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'
    $log = Join-Path $Work 'racer.log'; $stop = Join-Path $Work 'stop'; $ready = Join-Path $Work 'ready'
    Remove-Item -LiteralPath $log, $stop, $ready -Force -ErrorAction SilentlyContinue
    $cmd = "`"$ps`" -NoLogo -NoProfile -NonInteractive -ExecutionPolicy Bypass -File `"$copy`" -RacerPath `"$Path`" -RacerTarget `"$Target`" -RacerLog `"$log`" -RacerStop `"$stop`" -RacerReady `"$ready`" -RacerSeconds $Seconds"
    if ($Flip) { $cmd += " -RacerFlip" }
    $saved = $env:TEMP, $env:TMP
    $env:TEMP = $Work; $env:TMP = $Work
    try {
        $id = [BopRestricted]::Start($ps, $cmd)
    } finally {
        $env:TEMP, $env:TMP = $saved
    }
    # The process with its handle open: a later Kill or HasExited reaches this racer even after
    # Windows gave its id to another process.
    try {
        $proc = [System.Diagnostics.Process]::GetProcessById($id)
        $null = $proc.Handle
    } catch {
        throw "the junction racer (pid $id) exited at once: $($_.Exception.Message)"
    }
    return [pscustomobject]@{ Id = $id; Process = $proc; Log = $log; Stop = $stop; Ready = $ready }
}

# Runs a cmd.exe command line (cmd /d /c <Command>) with the racer's token: what any local user
# could do. Returns its exit code; a run past $Seconds is killed and throws.
function Invoke-AsNonAdmin([string]$Command, [int]$Seconds = 60) {
    if (-not ('BopRestricted' -as [type])) { Add-Type -TypeDefinition $LauncherSource }
    $cmd = Join-Path ([Environment]::GetFolderPath('System')) 'cmd.exe'
    $code = [BopRestricted]::Run($cmd, "`"$cmd`" /d /c $Command", [uint32]($Seconds * 1000))
    if ($code -eq -1) { throw "as a non-admin, cmd /c $Command did not finish within $Seconds s" }
    return $code
}

if ($RacerPath) {
    $ErrorActionPreference = 'Stop'
    try {
        Add-Type -TypeDefinition $RacerSource
        $who = [System.Security.Principal.WindowsIdentity]::GetCurrent()
        $admin = (New-Object System.Security.Principal.WindowsPrincipal($who)).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
        if ($RacerFlip) {
            $victims = [BopRacer]::Victims($RacerPath)
            Set-Content -LiteralPath $RacerReady -Value "admin=$admin"
            $result = [BopRacer]::Flip($victims, $RacerTarget, $RacerStop, $RacerHoldMs, $RacerSeconds)
        } else {
            Set-Content -LiteralPath $RacerReady -Value "admin=$admin"
            $result = [BopRacer]::Race($RacerPath, $RacerTarget, $RacerStop, $RacerSeconds)
        }
        Set-Content -LiteralPath $RacerLog -Value "$result admin=$admin"
    } catch {
        Set-Content -LiteralPath $RacerLog -Value "racer-failed $($_.Exception.Message)"
        if ($RacerReady) { Set-Content -LiteralPath $RacerReady -Value 'failed' }
    }
}
