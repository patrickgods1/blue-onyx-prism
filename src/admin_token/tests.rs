//! Tests of the API token ([`super`]): made once, moved from its old place, rotated, private,
//! compared, and the metrics token beside it.

use super::*;

/// A scratch folder, removed on drop (also when the test fails). A removal that fails, such
/// as antivirus holding a file on Windows, never fails a passing test.
struct Scratch(std::path::PathBuf);

impl std::ops::Deref for Scratch {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for Scratch {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dir() -> Scratch {
    let d = std::env::temp_dir().join(format!("bo_token_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Scratch(d)
}

fn hex64(t: &str) -> bool {
    t.len() == 64
        && t.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[test]
fn ensure_creates_once_and_keeps_the_token() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let (a, created) = ensure(&p).unwrap();
    assert!(created);
    assert!(hex64(a.reveal()), "not 256 bits of hex");
    let (b, created) = ensure(&p).unwrap();
    assert!(!created);
    assert_eq!(a.reveal(), b.reveal());
    assert_eq!(read(&p).unwrap().reveal(), a.reveal());
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().collect();
    assert_eq!(left.len(), 2, "the token and the lock only");
}

/// QA-231: concurrent first starts (the service and a CLI command) agree: exactly one makes
/// the token and every caller returns the one on disk (`auth/.lock` around load, write and
/// read back, an fs4 lock that conflicts between handles of one process too).
#[test]
fn concurrent_first_starts_return_the_token_on_disk() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let results: Vec<(AdminToken, bool)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8).map(|_| s.spawn(|| ensure(&p).unwrap())).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let on_disk = read(&p).unwrap();
    assert!(results.iter().all(|(t, _)| t.reveal() == on_disk.reveal()));
    assert_eq!(results.iter().filter(|(_, created)| *created).count(), 1);
}

/// QA-231: rotations racing first starts: every `ensure` returns a token that was on disk
/// at the time (the first one or a rotation's), and the file ends as the last writer's.
#[test]
fn rotations_and_first_starts_never_return_a_lost_token() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let (ensured, rotated): (Vec<AdminToken>, Vec<AdminToken>) = std::thread::scope(|s| {
        let ensures: Vec<_> = (0..6).map(|_| s.spawn(|| ensure(&p).unwrap().0)).collect();
        let rotates: Vec<_> = (0..3).map(|_| s.spawn(|| rotate(&p).unwrap())).collect();
        (
            ensures.into_iter().map(|h| h.join().unwrap()).collect(),
            rotates.into_iter().map(|h| h.join().unwrap()).collect(),
        )
    });
    let on_disk = read(&p).unwrap();
    // The file holds one of the rotations' tokens, or the first start's when every rotation
    // ran before it (then no rotation's token survives, and all ensures agree with it).
    let made: Vec<&str> = ensured
        .iter()
        .chain(rotated.iter())
        .map(AdminToken::reveal)
        .collect();
    assert!(
        made.contains(&on_disk.reveal()),
        "the file holds a returned token"
    );
    // At most one token came from a first start: every other ensure returned a token some
    // caller wrote (the first start's or a rotation's).
    let firsts: std::collections::HashSet<&str> = ensured
        .iter()
        .map(AdminToken::reveal)
        .filter(|t| !rotated.iter().any(|r| r.reveal() == *t))
        .collect();
    assert!(firsts.len() <= 1, "two first starts made a token each");
}

fn config_in(root: &Path) -> Config {
    Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    }
}

#[test]
fn prepare_makes_the_private_folder_when_it_is_missing() {
    let d = dir();
    let config = config_in(&d.join("not").join("yet"));
    let p = prepare(&config).unwrap();
    assert_eq!(p, path(&config));
    assert_eq!(p.parent().unwrap().file_name().unwrap(), "auth");
    assert!(p.parent().unwrap().is_dir());
    assert!(ensure(&p).unwrap().1);
}

#[test]
fn an_old_token_moves_into_the_auth_folder_unchanged() {
    let d = dir();
    let config = config_in(&d);
    let value = "ab".repeat(32);
    std::fs::write(old_path(&config), format!("{value}\n")).unwrap();
    let p = prepare(&config).unwrap();
    assert!(!old_path(&config).exists(), "the old file is gone");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), format!("{value}\n"));
    assert_eq!(read(&p).unwrap().reveal(), value);
    // The command prints that same token, and keeps doing so.
    assert_eq!(for_command(&config, false).unwrap().reveal(), value);
    assert_eq!(for_command(&config, false).unwrap().reveal(), value);
    // Nothing is left in either folder but the token, the lock and the auth folder.
    let mut top: Vec<String> = std::fs::read_dir(&d)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    top.sort();
    assert_eq!(top, ["auth"]);
    let mut inside: Vec<String> = std::fs::read_dir(p.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    inside.sort();
    assert_eq!(inside, [".lock", FILE_NAME]);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);
    }
}

#[test]
fn with_both_files_the_new_one_wins_and_the_old_stays() {
    let d = dir();
    let config = config_in(&d);
    let (old, new) = ("ab".repeat(32), "cd".repeat(32));
    let p = prepare(&config).unwrap();
    std::fs::write(&p, &new).unwrap();
    std::fs::write(old_path(&config), &old).unwrap();
    assert_eq!(migrate(&old_path(&config), &p).unwrap(), Migrated::BothKept);
    prepare(&config).unwrap();
    assert_eq!(std::fs::read_to_string(old_path(&config)).unwrap(), old);
    assert_eq!(for_command(&config, false).unwrap().reveal(), new);
    assert_eq!(migrate(&d.join("none"), &p).unwrap(), Migrated::Nothing);
}

/// The metrics token: its own file beside the API token, made by the first `--metrics`
/// (never at start), kept, replaced by `--rotate`; neither command touches the other token.
/// A token file of the user's own (the load test's `--token-file`) may hold either token:
/// its messages say "the token".
#[test]
fn a_file_of_another_name_is_just_the_token() {
    let d = dir();
    let p = d.join("scrape.txt");
    let e = format!("{:#}", read(&p).unwrap_err());
    assert!(e.contains("no request passes with the token"), "{e}");
    assert!(
        !e.contains("API token") && !e.contains("service's start"),
        "{e}"
    );
    std::fs::write(&p, "not a token").unwrap();
    let e = format!("{:#}", read(&p).unwrap_err());
    assert!(e.contains("with the token;") && !e.contains("API"), "{e}");
}

#[test]
fn the_metrics_token_is_its_own_file() {
    let d = dir();
    let config = config_in(&d);
    ensure_for(&config);
    let api = read(&path(&config)).unwrap();
    assert!(!metrics_path(&config).exists(), "not made at start");
    assert!(read_if_present(&metrics_path(&config)).unwrap().is_none());
    let e = format!("{:#}", read(&metrics_path(&config)).unwrap_err());
    assert!(e.contains("admin-token --metrics"), "{e}");
    let m = for_metrics_command(&config, false).unwrap();
    assert!(hex64(m.reveal()));
    assert_ne!(m.reveal(), api.reveal());
    assert_eq!(
        metrics_path(&config).parent(),
        path(&config).parent(),
        "in auth/"
    );
    assert_eq!(for_metrics_command(&config, false).unwrap(), m, "kept");
    let rotated = for_metrics_command(&config, true).unwrap();
    assert_ne!(rotated, m);
    assert_eq!(read(&metrics_path(&config)).unwrap(), rotated);
    assert_eq!(read(&path(&config)).unwrap(), api, "the API token stays");
    for_command(&config, true).unwrap();
    assert_eq!(read(&metrics_path(&config)).unwrap(), rotated);
    // A damaged file names its own command.
    std::fs::write(metrics_path(&config), "nope").unwrap();
    let e = format!("{:#}", read(&metrics_path(&config)).unwrap_err());
    assert!(e.contains("admin-token --metrics --rotate"), "{e}");
    assert!(read_if_present(&metrics_path(&config)).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        for_metrics_command(&config, true).unwrap();
        let mode = std::fs::metadata(metrics_path(&config))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}

/// The service makes the token at every start, and moves an old one first.
#[test]
fn the_service_ensures_the_token_and_moves_an_old_one() {
    let d = dir();
    let config = config_in(&d);
    ensure_for(&config);
    let made = read(&path(&config)).unwrap();
    ensure_for(&config);
    assert_eq!(
        read(&path(&config)).unwrap().reveal(),
        made.reveal(),
        "kept"
    );
    let d = dir();
    let config = config_in(&d);
    std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
    ensure_for(&config);
    assert!(!old_path(&config).exists());
    assert_eq!(read(&path(&config)).unwrap().reveal(), "ab".repeat(32));
}

/// An old config with `allow_remote_admin: true` rotates the token once (marker), never again,
/// and a config without the key never does.
#[test]
fn remote_admin_in_an_old_config_rotates_the_token_once() {
    let d = dir();
    let mut config = config_in(&d);
    std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
    ensure_for(&config);
    assert!(
        !rotate_once_after_remote_admin(&config).unwrap(),
        "key absent"
    );
    assert_eq!(read(&path(&config)).unwrap().reveal(), "ab".repeat(32));
    config.allow_remote_admin = true;
    assert!(rotate_once_after_remote_admin(&config).unwrap());
    let new = read(&path(&config)).unwrap();
    assert_ne!(new.reveal(), "ab".repeat(32));
    let marker = path(&config).parent().unwrap().join(ROTATED_MARKER);
    assert!(marker.is_file());
    assert!(
        !std::fs::read_to_string(&marker)
            .unwrap()
            .contains(new.reveal())
    );
    assert!(!rotate_once_after_remote_admin(&config).unwrap(), "once");
    assert_eq!(read(&path(&config)).unwrap().reveal(), new.reveal());
}

#[test]
fn rotating_through_the_command_replaces_the_moved_token() {
    let d = dir();
    let config = config_in(&d);
    std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
    let t = for_command(&config, true).unwrap();
    assert_ne!(t.reveal(), "ab".repeat(32));
    assert!(!old_path(&config).exists());
    assert_eq!(read(&path(&config)).unwrap().reveal(), t.reveal());
}

#[test]
fn ensure_never_replaces_a_file_it_cannot_use() {
    let d = dir();
    let p = d.join(FILE_NAME);
    std::fs::write(&p, "not a token").unwrap();
    let e = format!("{:#}", ensure(&p).unwrap_err());
    assert!(e.contains("--rotate"), "{e}");
    assert!(!e.contains("not a token"), "{e}");
    assert_eq!(std::fs::read_to_string(&p).unwrap(), "not a token");
}

#[test]
fn tokens_differ_and_rotate_replaces_the_file() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let (a, _) = ensure(&p).unwrap();
    let b = rotate(&p).unwrap();
    assert_ne!(a.reveal(), b.reveal());
    assert!(hex64(b.reveal()));
    assert_eq!(read(&p).unwrap().reveal(), b.reveal());
    // An unusable file does not stop a rotation: it is the way out.
    std::fs::write(&p, "").unwrap();
    assert!(hex64(rotate(&p).unwrap().reveal()));
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2, "token + lock");
}

/// A service and a CLI starting together: every caller gets the token that ends up on disk and
/// only one made it.
#[test]
fn concurrent_first_starts_agree_on_one_token() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let results: Vec<(AdminToken, bool)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..8).map(|_| s.spawn(|| ensure(&p).unwrap())).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let on_disk = read(&p).unwrap();
    for (t, _) in &results {
        assert_eq!(t.reveal(), on_disk.reveal());
    }
    assert_eq!(results.iter().filter(|(_, made)| *made).count(), 1);
}

/// A held `auth/.lock` holds `ensure` back: nothing is written until it is released.
#[test]
fn ensure_waits_for_the_auth_lock() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let held = crate::accounts::lock::lock(&d).unwrap();
    std::thread::scope(|s| {
        let h = s.spawn(|| ensure(&p).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(150));
        assert!(!p.exists(), "written while another holder had the lock");
        drop(held);
        assert!(h.join().unwrap().1);
    });
}

#[cfg(unix)]
#[test]
fn the_file_is_private_on_unix() {
    use std::os::unix::fs::PermissionsExt;
    let d = dir();
    let p = d.join(FILE_NAME);
    let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
    ensure(&p).unwrap();
    assert_eq!(mode(&p), 0o600);
    rotate(&p).unwrap();
    assert_eq!(mode(&p), 0o600);
}

/// Reading fails closed: nothing but one well-formed token counts, so an empty file can
/// never match an empty credential.
#[test]
fn read_refuses_everything_but_one_token() {
    let d = dir();
    let p = d.join(FILE_NAME);
    assert!(read(&p).is_err(), "missing");
    let good = "ab".repeat(32);
    for bad in [
        String::new(),
        "\n".into(),
        "abc".into(),
        format!("{good}a"),
        good.replace('a', "z"),
        format!("{good}\n{good}"),
        "A".repeat(10_000),
    ] {
        std::fs::write(&p, &bad).unwrap();
        let e = format!("{:#}", read(&p).unwrap_err());
        assert!(bad.len() < 8 || !e.contains(&bad), "{e}");
    }
    std::fs::write(&p, format!("{good}\n")).unwrap();
    assert_eq!(read(&p).unwrap().reveal(), good);
    // A directory in its place, what an unreadable file looks like on every OS.
    std::fs::remove_file(&p).unwrap();
    std::fs::create_dir(&p).unwrap();
    assert!(read(&p).is_err());
}

#[test]
fn matches_needs_the_exact_token() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let (t, _) = ensure(&p).unwrap();
    let value = t.reveal().to_string();
    assert!(t.matches(value.as_bytes()));
    assert!(!t.matches(b""));
    assert!(!t.matches(&value.as_bytes()[..63]));
    assert!(!t.matches(format!("{value}0").as_bytes()));
}

#[test]
fn debug_never_shows_the_value() {
    let d = dir();
    let p = d.join(FILE_NAME);
    let (t, _) = ensure(&p).unwrap();
    assert!(!format!("{t:?}").contains(t.reveal()));
}

/// A file that holds no token, at the place where earlier versions kept it, is neither moved nor
/// an error: the start still gets its token.
#[test]
fn an_old_file_without_a_token_is_left_alone() {
    for content in [&b"hunter2"[..], b"\xff\xfe not text", b""] {
        let d = dir();
        let config = config_in(&d);
        std::fs::write(old_path(&config), content).unwrap();
        ensure_for(&config);
        assert_eq!(std::fs::read(old_path(&config)).unwrap(), content);
        assert_ne!(read(&path(&config)).unwrap().reveal().as_bytes(), content);
    }
}

/// A link where earlier versions kept the token (every start looks there) is left alone: it is
/// not moved into `auth/`, its target keeps its mode, and a token of our own is made.
#[cfg(unix)]
#[test]
fn a_link_in_place_of_the_old_token_is_left_alone() {
    use std::os::unix::fs::PermissionsExt;
    let d = dir();
    let config = config_in(&d);
    let target = d.join("theirs");
    std::fs::write(&target, "ab".repeat(32)).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
    std::os::unix::fs::symlink(&target, old_path(&config)).unwrap();
    ensure_for(&config);
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o644, "the target's mode changed");
    let p = path(&config);
    assert!(std::fs::symlink_metadata(&p).unwrap().is_file());
    assert_ne!(read(&p).unwrap().reveal(), "ab".repeat(32));
    assert!(
        std::fs::symlink_metadata(old_path(&config))
            .unwrap()
            .is_symlink()
    );
}
