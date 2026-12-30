//! Tests of the process-tree primitives ([`super`]): process identity, group members and ending a
//! child or a group.

use super::*;

#[test]
fn stat_pgrp_is_field_5_counted_after_the_last_paren() {
    assert_eq!(parse_stat_pgrp("42 (sleep) S 1 4242 7 0"), Some(4242));
    assert_eq!(parse_stat_pgrp("42 (a) (b c)) S 1 4242 7"), Some(4242));
    assert_eq!(parse_stat_pgrp("42 (sleep) S 1"), None);
    assert_eq!(parse_stat_pgrp("no parens"), None);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn boot_id_is_stable() {
    let id = boot_id().expect("boot id");
    assert!(!id.is_empty());
    assert_eq!(boot_id(), Some(id));
}

/// A group whose leader exited still lists its other members.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn group_members_lists_a_group_after_its_leader_is_gone() {
    // The leader starts a background sleep (same group, its output not on the pipe) and
    // exits at once.
    let mut cmd = Command::new("/bin/sh");
    cmd.args(["-c", "sleep 30 >/dev/null 2>&1 & echo $!"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped());
    prepare(&mut cmd);
    let mut child = cmd.spawn().expect("spawn sh");
    let pid = child.id();
    let mut out = String::new();
    use std::io::Read as _;
    child
        .stdout
        .take()
        .expect("stdout")
        .read_to_string(&mut out)
        .expect("read");
    let member: u32 = out.trim().parse().expect("member pid");
    child.wait().expect("wait");
    let listed = group_members(pid).expect("listing works here");
    assert_eq!(listed, vec![member], "leader reaped, member left");
    kill_pid(member).expect("kill");
    assert!(wait_gone(member));
    let after = group_members(pid).expect("listing");
    assert!(
        after.iter().all(|&p| !running(p)),
        "group still has live members: {after:?}"
    );
    // Nobody's group: empty, not an error.
    assert_eq!(group_members(4_000_001), Some(Vec::new()));
}

#[test]
fn stat_start_is_field_22_counted_after_the_last_paren() {
    // Fields 3.. after the name; starttime (22) = 987654.
    let tail = "S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 987654 20 21";
    assert_eq!(
        parse_stat_start(&format!("42 (sleep) {tail}")),
        Some(987_654)
    );
    // A name holding spaces and parentheses.
    assert_eq!(
        parse_stat_start(&format!("42 (a) (b c)) {tail}")),
        Some(987_654)
    );
    assert_eq!(parse_stat_start("42 (sleep) S 1 2"), None);
    assert_eq!(parse_stat_start("no parens at all"), None);
    assert_eq!(
        parse_stat_start("42 (x) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 nan"),
        None
    );
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[test]
fn exe_path_of_self_is_the_current_exe() {
    let canon = |p: PathBuf| std::fs::canonicalize(&p).unwrap_or(p);
    let mine = exe_path(std::process::id()).expect("own exe path");
    let current = std::env::current_exe().expect("current_exe");
    assert_eq!(canon(mine), canon(current));
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[test]
fn start_time_of_self_is_stable() {
    let a = start_time(std::process::id()).expect("own start time");
    assert_eq!(start_time(std::process::id()), Some(a));
}

#[cfg(any(target_os = "linux", target_os = "macos", windows))]
#[test]
fn absent_process_has_no_identity() {
    // Above any pid_max (Linux 2^22, macOS 99999); Windows ids are multiples of 4.
    let pid = 4_000_001;
    assert_eq!(start_time(pid), None);
    assert_eq!(exe_path(pid), None);
}

#[cfg(unix)]
fn spawn(script: &str) -> std::process::Child {
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c").arg(script);
    cmd.stdin(std::process::Stdio::null());
    prepare(&mut cmd);
    cmd.spawn().expect("spawn sh")
}

/// Whether `pid` still exists as a process that is not a zombie.
#[cfg(unix)]
fn running(pid: u32) -> bool {
    let out = Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .expect("ps");
    let stat = String::from_utf8_lossy(&out.stdout);
    let stat = stat.trim();
    !stat.is_empty() && !stat.starts_with('Z')
}

#[cfg(unix)]
fn wait_gone(pid: u32) -> bool {
    (0..100).any(|_| {
        if running(pid) {
            std::thread::sleep(std::time::Duration::from_millis(50));
            false
        } else {
            true
        }
    })
}

/// Pids of the processes in group `pgid` other than the leader.
#[cfg(unix)]
fn members(pgid: u32) -> Vec<u32> {
    let out = Command::new("ps")
        .args(["-A", "-o", "pid=,pgid="])
        .output()
        .expect("ps");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let pid: u32 = it.next()?.parse().ok()?;
            let pg: u32 = it.next()?.parse().ok()?;
            (pg == pgid && pid != pgid).then_some(pid)
        })
        .collect()
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn child_identity_is_stable_and_differs_from_ours() {
    let mut child = spawn("exec sleep 30");
    let pid = child.id();
    let a = start_time(pid).expect("child start time");
    // `spawn` returns once `sh` runs; its `exec sleep` comes a moment later (on Linux the
    // exe still reads `dash` right after spawn). Exec keeps the process, so the start time
    // must not change while the exe does.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut exe = exe_path(pid).expect("child exe");
    while exe.file_name().and_then(|n| n.to_str()) != Some("sleep")
        && std::time::Instant::now() < deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(10));
        exe = exe_path(pid).expect("child exe");
    }
    assert_eq!(start_time(pid), Some(a));
    assert_ne!(Some(a), start_time(std::process::id()));
    assert_eq!(
        exe.file_name().and_then(|n| n.to_str()),
        Some("sleep"),
        "{exe:?}"
    );
    kill_group(pid).expect("kill");
    let _ = child.wait();
}

#[cfg(unix)]
#[test]
fn kill_group_ends_the_leader_and_its_children() {
    let mut child = spawn("sleep 30 & sleep 30");
    let pid = child.id();
    let mut kids = Vec::new();
    for _ in 0..100 {
        kids = members(pid);
        if !kids.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert!(!kids.is_empty(), "background sleep not seen");
    kill_group(pid).expect("kill_group");
    let status = child.wait().expect("wait");
    assert!(!status.success(), "leader was not killed: {status}");
    for k in kids {
        assert!(wait_gone(k), "group member {k} survived");
    }
}

#[cfg(unix)]
#[test]
fn kill_group_ends_a_stopped_group() {
    let mut child = spawn("sleep 30 & wait");
    let pid = child.id();
    let mut kids = Vec::new();
    for _ in 0..100 {
        kids = members(pid);
        if !kids.is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    signal_group(pid, Signal::Stop).expect("stop");
    kill_group(pid).expect("kill_group");
    let status = child.wait().expect("wait");
    assert!(!status.success());
    for k in kids {
        assert!(wait_gone(k), "stopped member {k} survived");
    }
}

#[cfg(unix)]
#[test]
fn signalling_a_gone_group_or_pid_is_ok() {
    let mut child = spawn("exit 0");
    let pid = child.id();
    child.wait().expect("wait");
    signal_group(pid, Signal::Term).expect("gone group is Ok");
    kill_group(pid).expect("gone group is Ok");
    kill_pid(pid).expect("gone pid is Ok");
}

#[cfg(unix)]
#[test]
fn kill_pid_ends_a_stopped_process() {
    let mut child = spawn("exec sleep 30");
    let pid = child.id();
    signal_group(pid, Signal::Stop).expect("stop");
    kill_pid(pid).expect("kill_pid");
    let status = child.wait().expect("wait");
    assert!(!status.success());
}

#[cfg(unix)]
#[test]
fn own_process_group_and_reserved_ids_are_refused() {
    let me = std::process::id();
    for pid in [0, 1, me, u32::MAX] {
        let e = kill_pid(pid).expect_err("refused");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{pid}: {e}");
    }
    for pg in [0, 1, u32::MAX] {
        let e = signal_group(pg, Signal::Cont).expect_err("refused");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{pg}: {e}");
    }
    // SAFETY: getpgrp has no preconditions.
    let own = u32::try_from(unsafe { libc::getpgrp() }).expect("pgrp");
    if own > 1 {
        let e = signal_group(own, Signal::Cont).expect_err("own group refused");
        assert_eq!(e.kind(), std::io::ErrorKind::InvalidInput, "{e}");
    }
}

#[cfg(windows)]
#[test]
fn kill_pid_ends_a_child_and_refuses_self() {
    let mut child = Command::new("cmd")
        .args(["/C", "ping -n 30 127.0.0.1 >NUL"])
        .spawn()
        .expect("spawn");
    let pid = child.id();
    assert!(start_time(pid).is_some());
    kill_pid(pid).expect("kill_pid");
    let _ = child.wait();
    assert_eq!(start_time(pid), None);
    assert!(kill_pid(std::process::id()).is_err());
}
