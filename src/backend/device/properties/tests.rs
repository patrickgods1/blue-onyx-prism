//! Tests of reading properties ([`super`]).

use super::*;

/// RA-085: a property value is copied without the crate's `unwrap` on non-UTF-8 text.
#[test]
fn property_strings_are_copied_lossily() {
    let s = std::ffi::CString::new(b"Intel(R) UHD \xff 630".to_vec()).unwrap();
    // SAFETY: a live NUL-terminated string.
    let copied = unsafe { copy_c_string(s.as_ptr()) }.unwrap();
    assert_eq!(copied, "Intel(R) UHD \u{fffd} 630");
    // SAFETY: null is allowed.
    assert_eq!(unsafe { copy_c_string(std::ptr::null()) }, None);
}
