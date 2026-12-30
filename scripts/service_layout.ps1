<#
.SYNOPSIS
    Where a release-archive install keeps its program and its data, and how an install in an
    earlier version's layout is recognised. Dot-sourced by scripts\install_service.ps1 (no
    parameters, defines functions only; needs scripts\data_folder.ps1).
.DESCRIPTION
    The service of a release-archive install runs with --config <data root>\
    blue_onyx_prism_config_service.json, the data root being %ProgramData%\BlueOnyxPrism by
    default (the MSI's folder, under the same rule: scripts\data_folder.ps1), and the install dir
    holds only the program: the service gets no permission there. Before the install dir gets its
    permissions it is walked once (Get-BopProgramTreeProblems, never entering a link): every
    entry's owner and every permission entry, inherited ones included, must leave the program to
    administrators.

    An install made by an earlier version of install_service.ps1 kept its config and data beside
    the program, in a folder its service could write. Nothing of it is moved or changed here
    (Get-BopOldLayout, Get-BopImagePathExe): the script stops before any change and names the
    steps to take by hand (Get-BopOldLayoutRefusal, docs/guides/install.md "Upgrading an archive install"). A move
    by this script would run as administrator over files the old service's account could still
    change, and every way of doing it found so far could be redirected.
#>

$BopConfigName = 'blue_onyx_prism_config_service.json'

# The MSI's UpgradeCode (packaging\windows\main.wxs; tests/it/service_layout_script.rs compares
# them): a machine with the MSI installed runs its service from that install, and this script
# would replace it.
$BopMsiUpgradeCode = '{6B1D7C52-3E0A-4F5B-9C6E-8A2F41D0B7E3}'

# The install dir's permissions: Administrators and SYSTEM full control, Users read and execute,
# OWNER RIGHTS read-permissions only (whoever owns a file there, an administrator who extracted it
# included, changes its permissions only as an administrator). Nothing for the service.
$BopInstallDacl = 'D:PAI(A;OICI;FA;;;S-1-5-32-544)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;S-1-5-32-545)(A;OICI;0x20000;;;S-1-3-4)'

# What beside an exe marks an earlier version's install: its config (any blue_onyx_prism_config*
# .json) and, when they hold anything, models and these folders (the release ships models empty).
$BopOldLayoutFolders = @('dataset', 'auth', 'training')

# Files and their names, read by handle (never a link's target), and a path's long spelling.
# Full Language only (Assert-BopFullLanguage).
if (-not ('BopFiles' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.Win32.SafeHandles;

public static class BopFiles {
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern SafeFileHandle CreateFileW(string name, uint access, uint share, IntPtr sa, uint disposition, uint flags, IntPtr template);
    [StructLayout(LayoutKind.Sequential)]
    struct Info { public uint Attributes, C1, C2, A1, A2, W1, W2, Volume, SizeHigh, SizeLow, Links, IndexHigh, IndexLow; }
    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool GetFileInformationByHandle(SafeFileHandle file, out Info info);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern IntPtr FindFirstFileNameW(string name, uint flags, ref uint length, StringBuilder link);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool FindNextFileNameW(IntPtr find, ref uint length, StringBuilder link);
    [DllImport("kernel32.dll")]
    static extern bool FindClose(IntPtr find);
    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern uint GetLongPathNameW(string shortPath, StringBuilder longPath, uint size);

    static Exception Failed(string what) {
        int e = Marshal.GetLastWin32Error();
        return new Win32Exception(e, what + ": " + new Win32Exception(e).Message);
    }

    // How many names the file or folder `path` has (hard links), opened by handle with
    // FILE_READ_ATTRIBUTES only, never through a link.
    public static uint Links(string path) {
        using (SafeFileHandle h = CreateFileW(path, 0x80, 7, IntPtr.Zero, 3, 0x02000000 | 0x00200000, IntPtr.Zero)) {
            if (h.IsInvalid) throw Failed(path);
            Info info;
            if (!GetFileInformationByHandle(h, out info)) throw Failed(path);
            return info.Links;
        }
    }

    // Every name of the file `path`, relative to its volume's root ("\dir\file").
    public static string[] Names(string path) {
        List<string> names = new List<string>();
        StringBuilder sb = new StringBuilder(32768);
        uint length = 32768;
        IntPtr find = FindFirstFileNameW(path, 0, ref length, sb);
        if (find == new IntPtr(-1)) throw Failed(path);
        try {
            names.Add(sb.ToString());
            while (true) {
                length = 32768;
                if (!FindNextFileNameW(find, ref length, sb)) {
                    if (Marshal.GetLastWin32Error() == 38) break;
                    throw Failed(path);
                }
                names.Add(sb.ToString());
            }
        } finally {
            FindClose(find);
        }
        return names.ToArray();
    }

    // The existing path `path` with every short (8.3) name spelled long, as Names gives them.
    public static string LongPath(string path) {
        StringBuilder sb = new StringBuilder(32768);
        if (GetLongPathNameW(path, sb, 32768) == 0) throw Failed(path);
        return sb.ToString();
    }
}
'@
}

# Every name of the file $Path as full paths (BopFiles::Names, relative to its volume: every name
# of a file is on its volume, so $Path's drive is theirs; a volume mounted in a folder gives names
# that match no folder here, so such a file counts as having a name elsewhere).
function Get-BopFileNames([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path)
    $drive = [System.IO.Path]::GetPathRoot($full).TrimEnd('\')
    return @([BopFiles]::Names($full) | ForEach-Object { $drive + $_ })
}

# Whether the full path $Path is one of $Folders or below one of them.
function Test-BopUnder([string]$Path, [string[]]$Folders) {
    foreach ($f in $Folders) {
        if ($Path -ieq $f -or $Path.StartsWith($f + '\', [System.StringComparison]::OrdinalIgnoreCase)) { return $true }
    }
    return $false
}

# The allow entries of the security descriptor $Sd (Get-BopAllowAces) that let an account outside
# $Writers change the object or what is made in it: every entry counts, inherited and inherit-only
# ones too. A tree extracted where every user may write (straight under C:\) and then moved into
# Program Files keeps the entries it inherited there, marked inherited, until its permissions are
# written again. A list (empty when none), or $null when the access list holds an entry of a kind
# Get-BopAllowAces does not read; call it without @() around it.
function Get-BopOpenAces($Sd, [string[]]$Writers) {
    $aces = Get-BopAllowAces $Sd
    if ($null -eq $aces) { return $null }
    return , @($aces | Where-Object { (($_.Mask -band (-bnot $BopReadOnly)) -ne 0) -and ($Writers -notcontains $_.Sid) })
}

# Why entries below the install dir $Dir could let an account outside $Owners / $Writers change
# what the service runs, empty when none (at most $Max): a junction, symbolic link or other
# reparse point; permissions that cannot be read, or no access list; an owner not in $Owners; any
# permission entry, inherited ones included (Get-BopOpenAces), letting an account outside
# $Writers change it; an exe or DLL with a second name (a hard link) and any other file with a
# name outside $Dir: the install dir's permissions, written next, would reach that name too.
function Get-BopProgramTreeProblems([string]$Dir, [string[]]$Owners, [string[]]$Writers, [int]$Max = 10) {
    $top = [BopFiles]::LongPath([System.IO.Path]::GetFullPath($Dir)).TrimEnd('\')
    $problems = New-Object System.Collections.Generic.List[string]
    $stack = New-Object System.Collections.Generic.Stack[System.IO.DirectoryInfo]
    $stack.Push((New-Object System.IO.DirectoryInfo($top)))
    $presentFlag = [System.Security.AccessControl.ControlFlags]::DiscretionaryAclPresent
    while ($stack.Count -gt 0 -and $problems.Count -lt $Max) {
        $folder = $stack.Pop()
        try {
            $entries = @($folder.EnumerateFileSystemInfos())
        } catch {
            $problems.Add("$($folder.FullName) cannot be listed ($(Get-BopOneLine $_.Exception.Message))")
            continue
        }
        foreach ($e in $entries) {
            if ($problems.Count -ge $Max) { break }
            $path = $e.FullName
            if (Test-BopLink $e.Attributes) { $problems.Add("$path is a junction, symbolic link or other reparse point"); continue }
            $isDir = $e -is [System.IO.DirectoryInfo]
            if ($isDir) { $stack.Push($e) }
            try {
                $sd = Get-BopEntrySd $path
            } catch {
                $problems.Add("the permissions of $path cannot be read ($(Get-BopOneLine $_.Exception.Message))")
                continue
            }
            $owner = if ($sd.Owner) { $sd.Owner.Value } else { '' }
            if ($Owners -notcontains $owner) {
                $problems.Add("$path is owned by $(if ($owner) { Get-BopName $owner } else { 'nobody' })")
                continue
            }
            if ((($sd.ControlFlags -band $presentFlag) -eq 0) -or ($null -eq $sd.DiscretionaryAcl)) {
                $problems.Add("$path has no access list at all, so every account may change it")
                continue
            }
            $open = Get-BopOpenAces $sd $Writers
            if ($null -eq $open) { $problems.Add("$path has a permission entry of a kind this script does not accept"); continue }
            if ($open.Count -gt 0) {
                $how = if (($open[0].Flags -band 0x10) -ne 0) { 'an entry it inherited' } else { 'an entry of its own' }
                $problems.Add("$path lets $(Get-BopName $open[0].Sid) change it (rights 0x$('{0:X}' -f $open[0].Mask), $how)")
                continue
            }
            if ($isDir) { continue }
            try {
                if ([BopFiles]::Links($path) -le 1) { continue }
                if ($e.Extension -ieq '.exe' -or $e.Extension -ieq '.dll') {
                    $problems.Add("$path has a second name (a hard link): a program file of the service must be a file of its own")
                    continue
                }
                $outside = @(Get-BopFileNames $path | Where-Object { -not (Test-BopUnder $_ @($top)) })
            } catch {
                $problems.Add("the names of $path cannot be read ($(Get-BopOneLine $_.Exception.Message))")
                continue
            }
            if ($outside.Count -gt 0) { $problems.Add("$path has another name outside the install dir, $($outside[0]) (a hard link, which shares its permissions)") }
        }
    }
    return $problems.ToArray()
}

# The install dir: exactly $BopInstallDacl, then every file and folder below it with an entry of
# its own, a protected or no access list reset to inherit it (a walk that never enters a link; a
# link found is a failure). Throws on any failure.
function Set-BopInstallDir([string]$Dir) {
    $top = [System.IO.Path]::GetFullPath($Dir).TrimEnd('\')
    Assert-BopNoLink $top $top
    Set-BopDacl $top $BopInstallDacl
    $changed = 0
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($top)
    while ($stack.Count -gt 0) {
        $d = $stack.Pop()
        Assert-BopNoLink $top $d
        foreach ($e in (New-Object System.IO.DirectoryInfo($d)).EnumerateFileSystemInfos()) {
            if (Test-BopLink $e.Attributes) { throw "$($e.FullName) in the install dir is a junction or symbolic link (made after the checks); remove it and run this script again." }
            $isDir = $e -is [System.IO.DirectoryInfo]
            if ($isDir) { $stack.Push($e.FullName) }
            try {
                if (Reset-BopLocalServiceEntry $top $e.FullName $isDir) { $changed++ }
            } catch {
                throw "The permissions of $($e.FullName) in the install dir could not be reset to the install dir's ($(Get-BopOneLine $_.Exception.Message)). The service stays disabled. As administrator, run icacls `"$($e.FullName)`" /reset, then run this script again."
            }
        }
    }
    if ($changed -gt 0) { Write-Host "Reset $changed files and folders in $top to inherit its permissions." }
}

# The program a service runs, from its command line ($PathName: Win32_Service.PathName, the
# registry's ImagePath): @{ Exe; Args }. Only the line install_service.ps1 and the MSI write is
# read: a full drive path of an .exe in double quotes, nothing else on its way (no %, which the
# Service Control Manager would expand in its own environment, not this one's), then optionally
# arguments after a space. Anything else throws why (refused, never skipped: an earlier install's
# data could be beside the program it runs); finding the folder is no security boundary, so an
# unquoted line is not resolved as Windows would.
function Get-BopImagePathExe([string]$PathName) {
    $t = ([string]$PathName).Trim()
    if (-not $t) { throw 'is empty' }
    if ($t -notmatch '^"([^"%]+)"(\s.*)?$') {
        throw "is not a full path of a program in double quotes, optionally followed by arguments ($t)"
    }
    $exe = $Matches[1]
    $rest = if ($Matches.Count -gt 2) { $Matches[2] } else { '' }
    if ($exe -notmatch '\.exe$') { throw "names $exe, which is no .exe" }
    $why = Get-BopPathProblem $exe
    if ($why) { throw "names $exe, which $why" }
    if ($exe -notmatch '^[A-Za-z]:\\') { throw "names $exe, which is no full path with its drive" }
    return [pscustomobject]@{ Exe = [System.IO.Path]::GetFullPath($exe); Args = $rest }
}

# The config a service's arguments name (--config <file>, --config "<file>" or --config=<file>;
# a relative one against $ExeDir, as the service resolves it), $null when none.
# uninstall_service.ps1 reads the same line with its own pattern (test-service-layout.ps1
# checks both).
function Get-BopConfigArg([string]$Arguments, [string]$ExeDir) {
    $c = $null
    if ($Arguments -match '--config(?:=|\s+)"([^"]+)"' -or $Arguments -match '--config(?:=|\s+)(\S+)') { $c = $Matches[1] }
    if ($c -and -not [System.IO.Path]::IsPathRooted($c)) { $c = Join-Path $ExeDir $c }
    return $c
}

# Whether $Path holds something: a file or link counts, a folder only when it is not empty.
function Test-BopHoldsData([string]$Path) {
    $a = Get-BopAttributes $Path
    if ($null -eq $a) { return $false }
    if ((Test-BopLink $a) -or ($a -band [System.IO.FileAttributes]::Directory) -eq 0) { return $true }
    foreach ($x in [System.IO.Directory]::EnumerateFileSystemEntries($Path)) { return $true }
    return $false
}

# What in the folder $Dir marks an install made by an earlier version of install_service.ps1,
# which kept its config and data beside the program: each blue_onyx_prism_config*.json, and
# models, dataset, auth and training when they hold anything (the release ships models empty, and
# an empty folder holds no data). Empty when nothing does or the folder is not there. Throws when
# the folder cannot be listed.
function Get-BopOldLayout([string]$Dir) {
    if ($null -eq (Get-BopAttributes $Dir)) { return @() }
    $found = New-Object System.Collections.Generic.List[string]
    foreach ($f in [System.IO.Directory]::EnumerateFiles($Dir)) {
        $n = [System.IO.Path]::GetFileName($f)
        if ($n -like 'blue_onyx_prism_config*.json') { $found.Add($n) }
    }
    foreach ($n in @('models') + $BopOldLayoutFolders) {
        if (Test-BopHoldsData (Join-Path $Dir $n)) { $found.Add($n) }
    }
    return $found.ToArray()
}

# The steps by hand from an earlier version's install in $Dir to the data root $DataRoot
# (docs/guides/install.md "Upgrading an archive install" lists the same). The new service stays
# Disabled from step 2 to step 7: it runs as the same virtual account the old one did, which can still
# change $Dir, so it must not run while data is copied out of there, and $Dir is deleted (step 5)
# before it starts.
function Get-BopUpgradeSteps([string]$Dir, [string]$DataRoot, [string]$ServiceName, [string]$StartName = '') {
    $cfg = Join-Path $DataRoot $BopConfigName
    return ("Upgrade by hand: " +
        "1) As administrator, stop and remove the old service: run scripts\uninstall_service.ps1 from $Dir (or: net stop $ServiceName, then sc.exe delete $ServiceName); it keeps the data. " +
        "2) Extract this release to a new folder (e.g. C:\Program Files\Blue Onyx Prism) and run its scripts\install_service.ps1 -NoStart, which makes the data root $DataRoot and leaves the service disabled. " +
        (Get-BopOldAccountNote $Dir $StartName) +
        "3) Check that sc.exe query $ServiceName says STOPPED, then, as administrator, copy what you want to keep with robocopy, which with /XJD /XJF copies no junction or symbolic link and follows none: robocopy ""$Dir\dataset"" ""$DataRoot\dataset"" /E /XJD /XJF, the same for models, and for training add /XD work (a run's work folder holds pickled checkpoints). " +
        "Copy the config to $cfg and read it: download_dir must be $DataRoot (without one the service would keep its data beside the program, which is refused), cache_dir $DataRoot\cache and log_path $DataRoot\logs (a relative one, or none for cache_dir, names the program's folder); a relative save_image_path named the old folder: name a folder in $DataRoot; models[].path, models[].classes and training.datasets that name files in $Dir must name the copies in $DataRoot; check the keys only the file sets: allowed_networks, detection_clients, tls_cert_path, tls_key_path, onnxruntime_dir, openvino_dir. " +
        "Never copy openvino, onnxruntime, tools, cache or auth: the service downloads or rebuilds them. " +
        "4) Run scripts\install_service.ps1 -NoStart again: it checks every folder and file the copied config names and that no link came along. " +
        "5) Delete the old folder with the new program's link-safe delete, as administrator: & ""<new folder>\blue-onyx-prism-service.exe"" --remove-data-folder ""$Dir"". " +
        "6) Sign-in data (auth) is not carried over: create your account again, as administrator, with blue-onyx-prism.exe --config ""$cfg"" user add <name> (the service makes a new HTTPS certificate and API token too). " +
        "7) Run scripts\install_service.ps1 without -NoStart, which sets the service to start automatically and starts it. docs/guides/install.md, ""Upgrading an archive install"", has the same steps.")
}

# What to do before copying out of $Dir when the old service ran as $StartName (its
# Win32_Service.StartName), an account that may still run programs while the data is copied
# (any of them could swap a folder for a junction between robocopy's check and its copy): empty
# for the service's own virtual account (NT SERVICE\..., gone with the service) and LocalSystem.
function Get-BopOldAccountNote([string]$Dir, [string]$StartName) {
    $n = $StartName.Trim()
    if (-not $n -or $n -ieq 'LocalSystem' -or $n -ieq 'NT AUTHORITY\SYSTEM' -or $n -like 'NT SERVICE\*') { return '' }
    $sid = $null
    if ($n -match '^(NT AUTHORITY\\)?LOCAL ?SERVICE$') { $sid = 'S-1-5-19' }
    if ($n -match '^(NT AUTHORITY\\)?NETWORK ?SERVICE$') { $sid = 'S-1-5-20' }
    if ($sid) {
        return ("Before step 3: the old service ran as $n, which Windows services that always run share, so they can change $Dir while you copy. " +
            "As administrator, first take it from that account: icacls ""$Dir"" /setowner *S-1-5-32-544 /t /c /l, then icacls ""$Dir"" /remove *$sid /t /c /l, and copy only if both report no failure. ")
    }
    return ("Before step 3: the old service ran as $n, whose programs could change $Dir while you copy. " +
        "Disable that account (a local one: net user <name> /active:no) and sign it out everywhere (or restart Windows) first. ")
}

# The refusal for an install in an earlier version's layout: $Dir (the install dir, or the folder
# of the program the existing service runs) holds $Found; the existing service runs as $StartName.
# Nothing is changed.
function Get-BopOldLayoutRefusal([string]$Dir, [string[]]$Found, [string]$DataRoot, [string]$ServiceName, [string]$StartName = '') {
    return ("$Dir holds $($Found -join ', '): the config and data of an install made by an earlier version of install_service.ps1, " +
        "which kept them beside the program, where its service could change them and the program. This version moves nothing out of such a folder " +
        "(the old service's account could redirect a move made as administrator). " + (Get-BopUpgradeSteps $Dir $DataRoot $ServiceName $StartName))
}

# The refusal when the only sign is a config in the install dir and no service is registered:
# most likely blue-onyx-prism.exe run there without --config.
function Get-BopStrayConfigRefusal([string]$Dir, [string[]]$Found, [string]$DataRoot) {
    return ("$Dir holds $($Found -join ', '), a config beside the program (perhaps from running blue-onyx-prism.exe without --config): " +
        "move it away, or follow the upgrade steps in docs/guides/install.md ""Upgrading an archive install"" if it is from an earlier install " +
        "(the service's config is $(Join-Path $DataRoot $BopConfigName)).")
}

# The product codes of installed MSIs of Blue Onyx Prism (Windows Installer's RelatedProducts of
# $BopMsiUpgradeCode), an empty list when none. Through InvokeMember: PowerShell 7 shows no
# methods on that COM object.
function Get-BopMsiProducts {
    $installer = New-Object -ComObject WindowsInstaller.Installer
    $list = $installer.GetType().InvokeMember('RelatedProducts', [System.Reflection.BindingFlags]::GetProperty, $null, $installer, @($BopMsiUpgradeCode))
    $out = @()
    $n = [int]$list.GetType().InvokeMember('Count', [System.Reflection.BindingFlags]::GetProperty, $null, $list, $null)
    for ($i = 0; $i -lt $n; $i++) {
        $out += [string]$list.GetType().InvokeMember('Item', [System.Reflection.BindingFlags]::GetProperty, $null, $list, @($i))
    }
    return $out
}

# The security descriptor (owner and DACL) of the file or folder $Path itself, never a link's
# target, as a RawSecurityDescriptor. Needs scripts\data_folder.ps1 ($BopAclExtensions).
function Get-BopEntrySd([string]$Path) {
    $sections = [System.Security.AccessControl.AccessControlSections]'Owner, Access'
    $a = [System.IO.File]::GetAttributes($Path)
    if (($a -band [System.IO.FileAttributes]::Directory) -ne 0) { $item = New-Object System.IO.DirectoryInfo($Path) } else { $item = New-Object System.IO.FileInfo($Path) }
    if ($BopAclExtensions) { $sec = $BopAclExtensions::GetAccessControl($item, $sections) } else { $sec = $item.GetAccessControl($sections) }
    return New-Object System.Security.AccessControl.RawSecurityDescriptor($sec.GetSecurityDescriptorSddlForm($sections))
}

# The SIDs that the entries of $Sd's DACL set on the object itself (not inherited) name.
function Get-BopExplicitSids($Sd) {
    if ($null -eq $Sd.DiscretionaryAcl) { return @() }
    return @($Sd.DiscretionaryAcl | Where-Object { -not $_.IsInherited -and $_.PSObject.Properties['SecurityIdentifier'] } | ForEach-Object { $_.SecurityIdentifier.Value } | Select-Object -Unique)
}

# Whether $Sd's DACL holds the grant install_service.ps1 gives the service on a folder the config
# names: an explicit Allow entry for $Sid that files and folders inside inherit (OI and CI;
# inherit-only counts, the contents are what the service writes) with at least Modify
# (0x1301bf). A read-only, deny or not-inherited entry naming the service is not that grant.
function Test-BopServiceGranted($Sd, [string]$Sid) {
    if ($null -eq $Sd.DiscretionaryAcl) { return $false }
    # ObjectInherit (1) and ContainerInherit (2), as numbers: Windows PowerShell cannot -band two
    # values of that byte-sized enum.
    $inherits = 3
    foreach ($ace in $Sd.DiscretionaryAcl) {
        if ($ace -isnot [System.Security.AccessControl.CommonAce] -or $ace.IsInherited) { continue }
        if ($ace.AceQualifier -ne [System.Security.AccessControl.AceQualifier]::AccessAllowed) { continue }
        if ($ace.SecurityIdentifier.Value -ne $Sid) { continue }
        if (([int]$ace.AceFlags -band $inherits) -ne $inherits) { continue }
        if (($ace.AccessMask -band 0x1301bf) -eq 0x1301bf) { return $true }
    }
    return $false
}

# The folders the users' profiles live in, each as written and by its long name: %SystemDrive%\Users,
# the folder above %PUBLIC%, ProfileList's ProfilesDirectory, and every profile ProfileList names
# (ProfileImagePath: a profile may live anywhere, D:\Profiles\pat say). Environment variables
# expanded; a value that cannot be read is skipped.
function Get-BopProfileRoots {
    $roots = New-Object System.Collections.Generic.List[string]
    $roots.Add("$env:SystemDrive\Users")
    if ($env:PUBLIC) { $roots.Add((Split-Path -Parent $env:PUBLIC)) }
    $list = 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\ProfileList'
    $top = Get-ItemProperty -Path $list -Name ProfilesDirectory -ErrorAction SilentlyContinue
    if ($top) { $roots.Add([Environment]::ExpandEnvironmentVariables([string]$top.ProfilesDirectory)) }
    foreach ($k in @(Get-ChildItem -Path $list -ErrorAction SilentlyContinue)) {
        $v = $k.GetValue('ProfileImagePath', $null)
        if ($v) { $roots.Add([Environment]::ExpandEnvironmentVariables([string]$v)) }
    }
    $out = New-Object System.Collections.Generic.List[string]
    foreach ($r in $roots) {
        if (-not $r -or $r -notmatch '^[A-Za-z]:\\') { continue }
        $r = $r.TrimEnd('\')
        $out.Add($r)
        try { $out.Add(([BopFiles]::LongPath($r)).TrimEnd('\')) } catch { }
    }
    return @($out | Select-Object -Unique)
}

# The DACL of the file or folder $Path itself as SDDL (one read, for walks over many entries).
# $Path may be a \\?\ path (Windows PowerShell 5.1 reads one past 260 characters only so).
function Get-BopAccessSddl([string]$Path, [bool]$IsDir) {
    $sections = [System.Security.AccessControl.AccessControlSections]::Access
    if ($IsDir) { $item = New-Object System.IO.DirectoryInfo($Path) } else { $item = New-Object System.IO.FileInfo($Path) }
    if ($BopAclExtensions) { $sec = $BopAclExtensions::GetAccessControl($item, $sections) } else { $sec = $item.GetAccessControl($sections) }
    return $sec.GetSecurityDescriptorSddlForm($sections)
}

# Why the DACL in $Sddl lets an account outside $Trusted in, $null when it does not: the rule of
# src/backend/acl.rs only_trusted, for what is below the data root. An entry set on the object
# itself (not inherited) that allows anything must name an account of $Trusted, OWNER RIGHTS
# (S-1-3-4) with no more than reading the permissions (0x120000), or CREATOR OWNER (S-1-3-0)
# inherit-only; an inherited one is held to that only for rights beyond reading ($BopReadOnly; the
# data root's (OI)(NP) read for Users reaches the files directly in it), which catches a file
# moved in that kept the entries it inherited elsewhere. Deny entries only take away. A NULL DACL,
# and an entry of any other kind (a conditional or object entry, which could name anyone), fail.
function Get-BopUntrustedEntry([string]$Sddl, [string[]]$Trusted) {
    try {
        $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor($Sddl)
    } catch {
        return "has permissions that cannot be read ($(Get-BopOneLine $_.Exception.Message))"
    }
    if ($null -eq $sd.DiscretionaryAcl) { return 'has no access list (a NULL DACL: every account may change it)' }
    foreach ($ace in $sd.DiscretionaryAcl) {
        if ($ace -isnot [System.Security.AccessControl.CommonAce] -or $ace.IsCallback) { return 'has a permission entry of a kind this script does not read (a conditional or object entry)' }
        $q = $ace.AceQualifier
        if ($q -eq [System.Security.AccessControl.AceQualifier]::AccessDenied) { continue }
        if ($q -ne [System.Security.AccessControl.AceQualifier]::AccessAllowed) { return 'has a permission entry of a kind this script does not read' }
        $mask = ([int64]$ace.AccessMask) -band 4294967295
        if ($mask -eq 0) { continue }
        $sid = $ace.SecurityIdentifier.Value
        if ($Trusted -contains $sid) { continue }
        if ($sid -eq 'S-1-3-4' -and ($mask -band (-bnot [int64]0x120000) -band 4294967295) -eq 0) { continue }
        # InheritOnly (8) as a number: Windows PowerShell cannot -band two values of that enum.
        if ($sid -eq 'S-1-3-0' -and ([int]$ace.AceFlags -band 8) -ne 0) { continue }
        if ($ace.IsInherited -and ($mask -band (-bnot $BopReadOnly) -band 4294967295) -eq 0) { continue }
        $how = if ($ace.IsInherited) { 'an inherited entry' } else { 'an entry of its own' }
        return "gives $(Get-BopSidName $sid) rights ($how, 0x$('{0:x}' -f $mask))"
    }
    return $null
}

# $Sid as "DOMAIN\name (S-1-...)", or the SID alone when it does not translate.
function Get-BopSidName([string]$Sid) {
    try {
        $n = (New-Object System.Security.Principal.SecurityIdentifier($Sid)).Translate([System.Security.Principal.NTAccount]).Value
        return "$n ($Sid)"
    } catch {
        return $Sid
    }
}

# The data root $Root walked from the top down through \\?\ paths (no 260-character limit in
# either PowerShell), never entering a junction, symbolic link or other reparse point:
# @{ Links: the reparse points below $Root, except those inside $Skip (tools: uv's caches and
# environments, which the service rebuilds and never copies anything out of); Open: the files and
# folders whose permissions let an account outside $Trusted in (Get-BopUntrustedEntry), each as
# "path: why" (an MSI install from before the service's own account left LocalService entries on
# protected folders such as auth\tls, which the data root's DACL does not reach); Count: the
# entries looked at }. At most $Max of Links and of Open. Paths are shown without \\?\, as
# GetFullPath spells $Root. A line every 10,000 entries says how far it got. Throws when a folder
# cannot be listed or permissions cannot be read: the caller refuses then (fails closed).
function Get-BopDataRootWalk([string]$Root, [string[]]$Trusted, [string]$Skip = '', [int]$Max = 5) {
    $top = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $skipFull = if ($Skip) { [System.IO.Path]::GetFullPath($Skip).TrimEnd('\') } else { '' }
    $long = '\\?\'
    $links = New-Object System.Collections.Generic.List[string]
    $open = New-Object System.Collections.Generic.List[string]
    $count = 0
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($long + $top)
    while ($stack.Count -gt 0) {
        $dir = $stack.Pop()
        foreach ($e in [System.IO.Directory]::EnumerateFileSystemEntries($dir)) {
            $count++
            if ($count % 10000 -eq 0) { Write-Host "  ... $count files and folders checked" }
            $shown = $e.Substring($long.Length)
            $a = [System.IO.File]::GetAttributes($e)
            if (Test-BopLink $a) {
                $inSkip = $skipFull -and $shown.StartsWith($skipFull + '\', [System.StringComparison]::OrdinalIgnoreCase)
                if (-not $inSkip -and $links.Count -lt $Max) { $links.Add($shown) }
                continue
            }
            $isDir = ($a -band [System.IO.FileAttributes]::Directory) -ne 0
            if ($open.Count -lt $Max) {
                $why = Get-BopUntrustedEntry (Get-BopAccessSddl $e $isDir) $Trusted
                if ($why) { $open.Add("${shown}: $why") }
            }
            if ($isDir) { $stack.Push($e) }
        }
    }
    return @{ Links = $links.ToArray(); Open = $open.ToArray(); Count = $count }
}
