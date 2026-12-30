//! Tests of the model's health ([`super`]): which outputs count as degenerate.

use super::*;

#[test]
fn degenerate_outputs() {
    use crate::model::{NamedOutput, OutputBuf};
    let out = |data: OutputBuf| NamedOutput {
        name: "o".into(),
        shape: vec![],
        data,
    };
    assert!(!outputs_degenerate(&[]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![0.0; 8]))]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0, 0.0, 0.5
    ]))]));
    // One overflowed logit among normal values is a working model; only zeros and
    // non-finite values everywhere are not.
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        1.0,
        f32::NAN
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        f32::INFINITY
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0,
        f32::NAN,
        0.0
    ]))]));
    // Zero labels with non-zero scores are a legitimate RT-DETR result.
    assert!(!outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0, 0])),
        out(OutputBuf::F32(vec![0.9, 0.2, 0.1]))
    ]));
    assert!(outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0])),
        out(OutputBuf::I32(vec![0])),
        out(OutputBuf::F32(vec![0.0]))
    ]));
}
