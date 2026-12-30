//! Tests of the folder rule's parts ([`super`]): the Unix owner and mode rules, and which Windows
//! path is a drive root. Whole verdicts on real folders are tested with the guard
//! (`load_guard/tests.rs`), whose helpers make those folders.

use super::*;

/// Unix rules (pure, tested everywhere): owner root or this user; no group / other write inside;
/// above, sticky folders may be world-writable and the user `sudo` ran for may own them.
#[test]
fn unix_rules() {
    const ME: u32 = 1000;
    assert_eq!(unix_entry_offender(0, 0o40755, false, ME), None);
    assert_eq!(unix_entry_offender(ME, 0o100644, false, ME), None);
    assert_eq!(
        unix_entry_offender(999, 0o100644, false, ME).as_deref(),
        Some("its owner (uid 999)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o40775, false, ME).as_deref(),
        Some("its group (mode 0775)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o100666, false, ME).as_deref(),
        Some("its group and others (mode 0666)")
    );
    assert_eq!(
        unix_entry_offender(0, 0o41777, false, ME).as_deref(),
        Some("its group and others (mode 1777)"),
        "sticky counts only above"
    );
    // A link's own mode means nothing; its owner still counts.
    assert_eq!(unix_entry_offender(0, 0o120777, true, ME), None);
    assert!(unix_entry_offender(999, 0o120777, true, ME).is_some());
    assert_eq!(unix_ancestor_offender(0, 0o41777, ME, None), None, "/tmp");
    assert_eq!(unix_ancestor_offender(ME, 0o40700, ME, None), None);
    assert!(unix_ancestor_offender(0, 0o40777, ME, None).is_some());
    assert!(unix_ancestor_offender(0, 0o40775, ME, None).is_some());
    assert!(unix_ancestor_offender(999, 0o40755, ME, None).is_some());
    // Run by `sudo` for uid 1001: their folders above count as this account's; not inside.
    assert_eq!(unix_ancestor_offender(1001, 0o40755, 0, Some(1001)), None);
    assert!(unix_ancestor_offender(1001, 0o40775, 0, Some(1001)).is_some());
    assert!(unix_ancestor_offender(1002, 0o40755, 0, Some(1001)).is_some());
    assert!(unix_entry_offender(1001, 0o40755, false, 0).is_some());
    // A link naming a folder above: its own owner counts.
    assert_eq!(unix_link_offender(0, ME, None), None);
    assert_eq!(unix_link_offender(1001, 0, Some(1001)), None);
    assert_eq!(
        unix_link_offender(999, ME, None).as_deref(),
        Some("its owner (uid 999)")
    );
    // Fix 3: where a missing path would be made, sticky is no excuse (another account makes the
    // path first in `/tmp`).
    assert_eq!(unix_creation_offender(0o40755), None);
    assert_eq!(unix_creation_offender(0o40700), None);
    assert_eq!(
        unix_creation_offender(0o41777).as_deref(),
        Some("its group and others (mode 1777)"),
        "/tmp"
    );
    assert_eq!(
        unix_creation_offender(0o40775).as_deref(),
        Some("its group (mode 0775)")
    );
    // `SUDO_UID` counts only for root, and never names root itself.
    assert_eq!(sudo_uid(0, Some("1001")), Some(1001));
    assert_eq!(sudo_uid(0, Some(" 1001\n")), Some(1001));
    assert_eq!(sudo_uid(1000, Some("1001")), None);
    assert_eq!(sudo_uid(0, Some("0")), None);
    assert_eq!(sudo_uid(0, Some("me")), None);
    assert_eq!(sudo_uid(0, None), None);
}

/// Windows: only a drive's root folder skips the delete right (Windows never deletes or renames
/// one); a folder on it, a share root and a drive-relative path do not.
#[cfg(windows)]
#[test]
fn only_a_drive_root_skips_the_delete_right() {
    for root in [r"C:\", r"d:\", r"\\?\C:\"] {
        assert!(is_drive_root(Path::new(root)), "{root}");
    }
    for other in [
        r"C:\ProgramData",
        r"C:\ProgramData\BlueOnyxPrism",
        r"\\?\C:\ProgramData",
        r"C:",
        r"\\server\share\",
        r"\\server\share\folder",
        r"\",
    ] {
        assert!(!is_drive_root(Path::new(other)), "{other}");
    }
}
