//! Test of a set's image files ([`super`]): the size limit.

use super::*;

#[test]
fn oversized_image_files_are_rejected() {
    let dir = crate::test_dirs::TempDir::new("img");
    let p = dir.join("big.jpg");
    std::fs::write(&p, vec![0u8; 100]).unwrap();
    assert_eq!(read_limited(&p, 100).unwrap().len(), 100);
    let e = read_limited(&p, 99).unwrap_err();
    assert!(format!("{e:#}").contains("big.jpg"), "{e:#}");
}
