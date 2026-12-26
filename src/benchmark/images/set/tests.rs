//! Test of a set's image files ([`super`]): the size limit.

use super::*;

#[test]
fn oversized_image_files_are_rejected() {
    let dir = std::env::temp_dir().join(format!("bop-img-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("big.jpg");
    std::fs::write(&p, vec![0u8; 100]).unwrap();
    assert_eq!(read_limited(&p, 100).unwrap().len(), 100);
    let e = read_limited(&p, 99).unwrap_err();
    assert!(format!("{e:#}").contains("big.jpg"), "{e:#}");
    std::fs::remove_dir_all(&dir).ok();
}
