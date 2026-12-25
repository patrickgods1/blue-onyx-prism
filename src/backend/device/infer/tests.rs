//! Tests of reading outputs ([`super`]): value counts and half floats.

use super::*;

/// S2b: an output shape's value count overflows to an error, never a wrapped small number.
#[test]
fn shape_len_refuses_an_overflow() {
    use super::shape_len;
    assert_eq!(shape_len(&[1, 300, 6]).unwrap(), 1800);
    assert_eq!(shape_len(&[]).unwrap(), 1);
    assert_eq!(shape_len(&[4, 0, 9]).unwrap(), 0);
    assert!(shape_len(&[usize::MAX, 2]).is_err());
    assert!(shape_len(&[1 << 33, 1 << 33, 1]).is_err());
    let e = shape_len(&[usize::MAX / 2 + 1, 2]).unwrap_err().to_string();
    assert!(e.contains("shape"), "{e}");
}

#[test]
fn half_conversion() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3c00), 1.0);
    assert_eq!(f16_to_f32(0xc000), -2.0);
    assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
    assert_eq!(f16_to_f32(0x7bff), 65504.0);
    assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
    assert!(f16_to_f32(0x7c00).is_infinite());
    assert!(f16_to_f32(0x7e00).is_nan());
}
