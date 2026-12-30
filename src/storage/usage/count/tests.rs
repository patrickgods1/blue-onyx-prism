//! Tests of the counting ([`super`]): what a row holds, frees and shares, and the totals.

use super::*;
use crate::test_dirs::TempDir;

fn put(p: &Path, n: usize) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, vec![0u8; n]).unwrap();
}

fn link(from: &Path, to: &Path) {
    std::fs::create_dir_all(to.parent().unwrap()).unwrap();
    std::fs::hard_link(from, to).unwrap();
}

#[test]
fn a_row_holds_frees_and_shares() {
    let d = TempDir::new("count-row");
    put(&d.join("ds/a.jpg"), 1000);
    put(&d.join("own/b.jpg"), 300);
    put(&d.join("e/labels.txt"), 7);
    // Two names here only; one name in the dataset; one in a folder no row reads.
    put(&d.join("e/c.bin"), 50);
    link(&d.join("e/c.bin"), &d.join("e/sub/c.bin"));
    link(&d.join("ds/a.jpg"), &d.join("e/a.jpg"));
    link(&d.join("own/b.jpg"), &d.join("e/b.jpg"));
    let mut disk = Disk::default();
    let ds = disk.read(&[d.join("ds")], Kind::Dataset);
    assert_eq!((ds.held, ds.freed, ds.elsewhere), (1000, 0, 1000));
    let e = disk.read(&[d.join("e")], Kind::Data);
    assert_eq!(
        e,
        Used {
            held: 1357,
            freed: 57,
            in_dataset: 1000,
            elsewhere: 300,
            dirs: vec![DirBytes {
                held: 1357,
                freed: 57,
            }],
        }
    );
    assert_eq!((disk.total(), disk.rebuilt()), (1357, 0));
    assert_eq!(e.freed, crate::training::retry::disk_use(&d.join("e")));
}

/// Files of two folders of one row: deleting both frees what they share, and the folders' sizes add
/// up to the row's.
#[test]
fn the_folders_of_a_row_add_up() {
    let d = TempDir::new("count-dirs");
    put(&d.join("r1/a"), 100);
    link(&d.join("r1/a"), &d.join("r2/a"));
    put(&d.join("r2/b"), 5);
    let mut disk = Disk::default();
    let dirs = [d.join("r1"), d.join("r2"), d.join("missing")];
    let u = disk.read(&dirs, Kind::Rebuilt);
    assert_eq!((u.held, u.freed), (105, 105));
    let held: Vec<u64> = u.dirs.iter().map(|d| d.held).collect();
    let freed: Vec<u64> = u.dirs.iter().map(|d| d.freed).collect();
    assert_eq!(
        (held.as_slice(), freed.as_slice()),
        (&[100, 5, 0][..], &[100, 5, 0][..])
    );
    assert_eq!((disk.total(), disk.rebuilt()), (105, 105));
    // A single file is a row's folder too.
    let u = disk.read(&[d.join("r2/b")], Kind::Data);
    assert_eq!(u.held, 5);
    assert_eq!(disk.total(), 105, "inside r2");
}

/// The total counts a folder inside another, and one read twice, once, in whichever order.
#[test]
fn a_folder_inside_another_is_in_the_total_once() {
    let d = TempDir::new("count-nested");
    put(&d.join("ds/a"), 1000);
    put(&d.join("ds/training/b"), 10);
    // A name that starts with the other's is another folder.
    put(&d.join("ds2/c"), 3);
    let (outer, inner) = (d.join("ds"), d.join("ds/training"));
    for order in [
        [outer.clone(), inner.clone(), inner.clone()],
        [inner.clone(), inner, outer],
    ] {
        let mut disk = Disk::default();
        for dir in order {
            disk.read(&[dir], Kind::Data);
        }
        assert_eq!(disk.total(), 1010);
        disk.read(&[d.join("ds2")], Kind::Data);
        assert_eq!(disk.total(), 1013);
    }
}

/// What is safe to clear is in no row, also when the config writes its folder another way.
#[test]
fn safe_folders_and_files_are_left_out() {
    let d = TempDir::new("count-safe");
    put(&d.join("ds/a"), 1000);
    put(&d.join("ds/work/x"), 70);
    put(&d.join("ds/old.log"), 9);
    let safe = [d.join("ds/../ds/work"), d.join("ds/old.log")];
    let mut disk = Disk::without(safe.iter().map(PathBuf::as_path));
    assert_eq!(disk.read(&[d.join("ds")], Kind::Dataset).held, 1000);
    assert_eq!(disk.read(&[d.join("ds/work")], Kind::Data).held, 0);
    assert_eq!(disk.total(), 1000);
}
