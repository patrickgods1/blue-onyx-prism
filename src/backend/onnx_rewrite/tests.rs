//! Tests of the ONNX graph rewrites ([`super`]) on small built models: each rewritten operator, what
//! is left alone, the size limit and the cache file.

use super::onnx::*;
use super::proto::*;
use super::test_models::*;
use super::*;

#[test]
fn summary_lists_counts() {
    let mut c = BTreeMap::new();
    c.insert("Split".to_string(), 3);
    c.insert("HardSigmoid".to_string(), 51);
    assert_eq!(summary(&c), "HardSigmoid x51, Split x3");
}

#[test]
fn unknown_fields_and_untouched_nodes_are_preserved() {
    let mut unknown = Writer::default();
    unknown.string(999, "keep me");
    unknown.int(1000, 42);
    // An untouched node with an unknown field of its own.
    let mut relu = node("Relu", "relu", &["y"], &["z"], &[]);
    relu.extend_from_slice(&unknown.buf);
    let hs = node("HardSigmoid", "hs", &["x"], &["y"], &[]);
    let weights = tensor_f32("w", &[2], &[1.0, 2.0], DT_FLOAT);
    let g = G {
        nodes: vec![hs, relu.clone()],
        inits: vec![weights.clone()],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[1, 2]))],
        outputs: vec![value_info("z", DT_FLOAT, None)],
        extra: unknown.buf.clone(),
        ..G::default()
    };
    let m = model(13, &g, &unknown.buf);
    let r = rewritten(&m, &RewriteOptions::COREML);
    let contains = |hay: &[u8], needle: &[u8]| hay.windows(needle.len()).any(|w| w == needle);
    let out = parse_fields(&r.bytes).unwrap();
    // Model-level unknown fields, verbatim.
    assert!(
        out.iter()
            .any(|f| f.num == 999 && f.value == Value::Len(b"keep me"))
    );
    assert!(
        out.iter()
            .any(|f| f.num == 1000 && f.value == Value::Varint(42))
    );
    let gb = get_len(&out, MODEL_GRAPH).unwrap();
    let gf = parse_fields(gb).unwrap();
    assert!(
        gf.iter()
            .any(|f| f.num == 999 && f.value == Value::Len(b"keep me"))
    );
    assert!(gf.iter().any(|f| f.num == 1000));
    // The untouched node and the weights, byte for byte.
    assert!(contains(gb, &relu));
    assert!(contains(gb, &weights));
    assert_eq!(get_str(&gf, 2).unwrap(), "test");
    assert_eq!(get_int(&out, 1), Some(8));
    let v = view(&r.bytes);
    assert_eq!(v.ops(), ["Mul", "Add", "Clip", "Relu"]);
    assert_eq!(
        v.metadata,
        [(
            "blue_onyx_prism.rewrite".to_string(),
            format!("v{REWRITER_VERSION}: HardSigmoid x1")
        )]
    );
}

#[test]
fn hard_sigmoid_opset_11_plus_uses_clip_inputs() {
    let hs = node(
        "HardSigmoid",
        "/act/HardSigmoid",
        &["x"],
        &["y"],
        &[attr_f("alpha", 1.0 / 6.0), attr_f("beta", 0.5)],
    );
    let m = single(12, hs, &["y"], &[1, 4]);
    let r = rewritten(&m, &RewriteOptions::COREML);
    assert_eq!(r.counts.get("HardSigmoid"), Some(&1));
    let v = view(&r.bytes);
    assert_eq!(v.ops(), ["Mul", "Add", "Clip"]);
    let (mul, add, clip) = (&v.nodes[0], &v.nodes[1], &v.nodes[2]);
    assert_eq!(mul.1[0], "x");
    assert_eq!(v.f32_of(&mul.1[1]), 1.0f32 / 6.0);
    assert_eq!(add.1[0], mul.2[0]);
    assert_eq!(v.f32_of(&add.1[1]), 0.5);
    assert_eq!(clip.1[0], add.2[0]);
    assert_eq!(v.f32_of(&clip.1[1]), 0.0);
    assert_eq!(v.f32_of(&clip.1[2]), 1.0);
    assert_eq!(clip.2, ["y"]);
    assert!(clip.3.is_empty());
    // Shared constants: 1/6, 0.5, 0 and 1.
    assert_eq!(v.inits.len(), 4);
    // Fresh names, never reusing graph names.
    assert!(mul.2[0].starts_with("y/bop_mul"));
}

#[test]
fn hard_sigmoid_defaults_and_old_clip() {
    // alpha/beta default to 0.2/0.5; before opset 11 Clip takes min/max attributes.
    let hs = node("HardSigmoid", "", &["x"], &["y"], &[]);
    let m = single(10, hs, &["y"], &[2]);
    let v = view(&rewritten(&m, &RewriteOptions::COREML).bytes);
    assert_eq!(v.ops(), ["Mul", "Add", "Clip"]);
    assert_eq!(v.f32_of(&v.nodes[0].1[1]), 0.2);
    assert_eq!(v.f32_of(&v.nodes[1].1[1]), 0.5);
    let clip = &v.nodes[2];
    assert_eq!(clip.1.len(), 1);
    assert_eq!(
        clip.3,
        [
            ("min".to_string(), Some(0.0), vec![]),
            ("max".to_string(), Some(1.0), vec![])
        ]
    );
    assert_eq!(v.inits.len(), 2);
    // Before opset 7 (no broadcasting Mul/Add) nothing is rewritten.
    let hs = node("HardSigmoid", "", &["x"], &["y"], &[]);
    match rewrite(&single(6, hs, &["y"], &[2]), &RewriteOptions::ALL).unwrap() {
        Outcome::Unchanged { skipped } => {
            assert!(skipped[0].contains("opset 6"), "{skipped:?}")
        }
        o => panic!("{o:?}"),
    }
}

#[test]
fn hard_swish_multiplies_by_x() {
    let hs = node("HardSwish", "/act/HardSwish", &["x"], &["y"], &[]);
    let m = single(17, hs, &["y"], &[1, 8]);
    let r = rewritten(&m, &RewriteOptions::COREML);
    assert_eq!(r.counts.get("HardSwish"), Some(&1));
    let v = view(&r.bytes);
    assert_eq!(v.ops(), ["Mul", "Add", "Clip", "Mul"]);
    assert_eq!(v.f32_of(&v.nodes[0].1[1]), 1.0f32 / 6.0);
    assert_eq!(v.f32_of(&v.nodes[1].1[1]), 0.5);
    let last = &v.nodes[3];
    assert_eq!(last.1, ["x".to_string(), v.nodes[2].2[0].clone()]);
    assert_eq!(last.2, ["y"]);
    assert_ne!(v.nodes[2].2[0], "y");
}

#[test]
fn float16_and_double_scalars_follow_the_input_type() {
    for (dt, size) in [(DT_FLOAT16, 2usize), (DT_DOUBLE, 8)] {
        let g = G {
            nodes: vec![node("HardSwish", "hs", &["x"], &["y"], &[])],
            inputs: vec![value_info("x", dt, Some(&[4]))],
            outputs: vec![value_info("y", dt, None)],
            ..G::default()
        };
        let v = view(&rewritten(&model(14, &g, &[]), &RewriteOptions::COREML).bytes);
        let (t, dims, raw) = &v.inits[&v.nodes[0].1[1]];
        assert_eq!((*t, dims.len(), raw.len()), (dt, 0, size));
        if dt == DT_FLOAT16 {
            assert_eq!(raw[..], 0x3155u16.to_le_bytes());
        } else {
            assert_eq!(
                f64::from_le_bytes(raw[..].try_into().unwrap()),
                f64::from(1.0f32 / 6.0)
            );
        }
    }
}

#[test]
fn unknown_element_type_in_mixed_precision_model_is_skipped() {
    // The HardSigmoid input has no recorded type and the model also holds f16 data: the
    // scalar type cannot be chosen safely.
    let g = G {
        nodes: vec![
            node(
                "Cast",
                "c",
                &["x"],
                &["h"],
                &[attr_i("to", i64::from(DT_FLOAT16))],
            ),
            node("HardSigmoid", "hs", &["h"], &["y"], &[]),
        ],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[4]))],
        outputs: vec![value_info("y", DT_FLOAT16, None)],
        ..G::default()
    };
    match rewrite(&model(13, &g, &[]), &RewriteOptions::COREML).unwrap() {
        Outcome::Unchanged { skipped } => {
            assert_eq!(skipped.len(), 1);
            assert!(
                skipped[0].contains("element type of 'h' unknown"),
                "{skipped:?}"
            );
        }
        o => panic!("{o:?}"),
    }
}

#[test]
fn split_attribute_form_becomes_slices() {
    // YOLOv5 head: Split(axis=4, split=[2,2,4]) on a 5-D tensor, opset 12.
    let sp = node(
        "Split",
        "split",
        &["x"],
        &["a", "b", "c"],
        &[attr_i("axis", 4), attr_ints("split", &[2, 2, 4], false)],
    );
    let m = single(12, sp, &["a", "b", "c"], &[1, 3, 80, 80, 8]);
    let r = rewritten(&m, &RewriteOptions::COREML);
    assert_eq!(r.counts.get("Split"), Some(&1));
    let v = view(&r.bytes);
    assert_eq!(v.ops(), ["Slice", "Slice", "Slice"]);
    let mut ranges = Vec::new();
    for (j, out) in ["a", "b", "c"].iter().enumerate() {
        let n = &v.nodes[j];
        assert_eq!(n.1.len(), 4);
        assert_eq!(n.1[0], "x");
        assert_eq!(n.2, [out.to_string()]);
        assert_eq!(v.i64s_of(&n.1[3]), [4]);
        ranges.push((v.i64s_of(&n.1[1])[0], v.i64s_of(&n.1[2])[0]));
    }
    assert_eq!(ranges, [(0, 2), (2, 4), (4, 8)]);
    // starts 0/2/4, ends 2/4/8 and axes 4, shared: 0,2,4,8 -> 4 tensors ([4] doubles as axes).
    assert_eq!(v.inits.len(), 4);
    // Packed `split` ints parse the same.
    let sp = node(
        "Split",
        "split",
        &["x"],
        &["a", "b"],
        &[attr_i("axis", -1), attr_ints("split", &[3, 5], true)],
    );
    let v = view(&rewritten(&single(12, sp, &["a", "b"], &[8]), &RewriteOptions::COREML).bytes);
    assert_eq!(v.i64s_of(&v.nodes[1].1[1]), [3]);
    assert_eq!(v.i64s_of(&v.nodes[1].1[2]), [8]);
    assert_eq!(v.i64s_of(&v.nodes[1].1[3]), [-1]);
}

#[test]
fn split_before_opset_10_uses_slice_attributes() {
    let sp = node(
        "Split",
        "split",
        &["x"],
        &["a", "b"],
        &[attr_i("axis", 1), attr_ints("split", &[1, 3], false)],
    );
    let v = view(
        &rewritten(
            &single(9, sp, &["a", "b"], &[2, 4]),
            &RewriteOptions::COREML,
        )
        .bytes,
    );
    assert_eq!(v.ops(), ["Slice", "Slice"]);
    assert!(v.inits.is_empty());
    assert_eq!(v.nodes[1].1, ["x"]);
    assert_eq!(
        v.nodes[1].3,
        [
            ("starts".to_string(), None, vec![1]),
            ("ends".to_string(), None, vec![4]),
            ("axes".to_string(), None, vec![1])
        ]
    );
}

#[test]
fn equal_split_needs_the_dimension() {
    // Opset 11 without `split`: equal parts of the known dimension.
    let sp = node("Split", "s", &["x"], &["a", "b"], &[attr_i("axis", 1)]);
    let v = view(
        &rewritten(
            &single(11, sp, &["a", "b"], &[1, 6]),
            &RewriteOptions::COREML,
        )
        .bytes,
    );
    assert_eq!(v.i64s_of(&v.nodes[1].1[1]), [3]);
    assert_eq!(v.i64s_of(&v.nodes[1].1[2]), [6]);
    // Unknown (symbolic) dimension: skipped with a reason.
    let sp = node("Split", "s", &["x"], &["a", "b"], &[attr_i("axis", 1)]);
    match rewrite(
        &single(11, sp, &["a", "b"], &[1, -1]),
        &RewriteOptions::COREML,
    )
    .unwrap()
    {
        Outcome::Unchanged { skipped } => {
            assert!(skipped[0].contains("needs its shape"), "{skipped:?}")
        }
        o => panic!("{o:?}"),
    }
}

#[test]
fn split_opset_13_input_from_initializer_or_constant() {
    for (raw, constant) in [(true, false), (false, false), (true, true)] {
        let sizes = tensor_i64("sizes", &[2, 6], raw);
        let mut g = G {
            nodes: vec![node(
                "Split",
                "s",
                &["x", "sizes"],
                &["a", "b"],
                &[attr_i("axis", 0)],
            )],
            inputs: vec![value_info("x", DT_FLOAT, Some(&[8]))],
            outputs: vec![
                value_info("a", DT_FLOAT, None),
                value_info("b", DT_FLOAT, None),
            ],
            ..G::default()
        };
        if constant {
            g.nodes.insert(
                0,
                node("Constant", "k", &[], &["sizes"], &[attr_t("value", sizes)]),
            );
        } else {
            g.inits.push(sizes);
        }
        let m = model(13, &g, &[]);
        // CoreML takes opset-13 Split as is.
        assert!(matches!(
            rewrite(&m, &RewriteOptions::COREML).unwrap(),
            Outcome::Unchanged { .. }
        ));
        let v = view(&rewritten(&m, &RewriteOptions::ALL).bytes);
        // The sizes tensor/Constant is dropped once no node reads it.
        assert_eq!(v.ops(), ["Slice", "Slice"], "raw {raw} constant {constant}");
        assert!(!v.inits.contains_key("sizes"));
        assert_eq!(v.i64s_of(&v.nodes[1].1[1]), [2]);
        assert_eq!(v.i64s_of(&v.nodes[1].1[2]), [8]);
    }
    // Still read by another node: kept.
    let g = G {
        nodes: vec![
            node("Split", "s", &["x", "sizes"], &["a", "b"], &[]),
            node("Identity", "i", &["sizes"], &["c"], &[]),
        ],
        inits: vec![tensor_i64("sizes", &[2, 6], true)],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[8]))],
        ..G::default()
    };
    let v = view(&rewritten(&model(13, &g, &[]), &RewriteOptions::ALL).bytes);
    assert!(v.inits.contains_key("sizes"));
    // Non-constant sizes: skipped.
    let g = G {
        nodes: vec![node("Split", "s", &["x", "dyn"], &["a", "b"], &[])],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[8]))],
        ..G::default()
    };
    match rewrite(&model(13, &g, &[]), &RewriteOptions::ALL).unwrap() {
        Outcome::Unchanged { skipped } => assert!(skipped[0].contains("not a constant")),
        o => panic!("{o:?}"),
    }
}

#[test]
fn split_opset_18_num_outputs() {
    // 10 into 3 parts: ceil chunks 4, 4, 2.
    let sp = node(
        "Split",
        "s",
        &["x"],
        &["a", "b", "c"],
        &[attr_i("axis", -1), attr_i("num_outputs", 3)],
    );
    let v = view(
        &rewritten(
            &single(18, sp, &["a", "b", "c"], &[2, 10]),
            &RewriteOptions::ALL,
        )
        .bytes,
    );
    let r: Vec<_> = v
        .nodes
        .iter()
        .map(|n| (v.i64s_of(&n.1[1])[0], v.i64s_of(&n.1[2])[0]))
        .collect();
    assert_eq!(r, [(0, 4), (4, 8), (8, 10)]);
    // From value_info rather than graph inputs.
    let g = G {
        nodes: vec![
            node("Relu", "r", &["x"], &["t"], &[]),
            node(
                "Split",
                "s",
                &["t"],
                &["a", "b"],
                &[attr_i("axis", 0), attr_i("num_outputs", 2)],
            ),
        ],
        inputs: vec![value_info("x", DT_FLOAT, None)],
        value_info: vec![value_info("t", DT_FLOAT, Some(&[6, 2]))],
        ..G::default()
    };
    let v = view(&rewritten(&model(18, &g, &[]), &RewriteOptions::ALL).bytes);
    assert_eq!(v.ops(), ["Relu", "Slice", "Slice"]);
    assert_eq!(v.i64s_of(&v.nodes[2].1[1]), [3]);
    // No shape anywhere: skipped, logged.
    let sp = node(
        "Split",
        "s",
        &["x"],
        &["a", "b"],
        &[attr_i("num_outputs", 2)],
    );
    let g = G {
        nodes: vec![sp],
        inputs: vec![value_info("x", DT_FLOAT, None)],
        ..G::default()
    };
    match rewrite(&model(18, &g, &[]), &RewriteOptions::ALL).unwrap() {
        Outcome::Unchanged { skipped } => assert!(skipped[0].starts_with("Split 's'")),
        o => panic!("{o:?}"),
    }
}

/// BE-05: values parsed from the model near `i64::MAX` must skip the node with a reason, never
/// overflow (debug: panic; release: wrapped Slice/Reshape bounds in the cache file).
#[test]
fn overflowing_split_and_flatten_values_are_skipped() {
    let skipped_of = |o: Outcome| match o {
        Outcome::Unchanged { skipped } => skipped,
        o => panic!("{o:?}"),
    };
    // Split(split=[i64::MAX, 1]) at opset 12 (attribute form, COREML options).
    let sp = node(
        "Split",
        "big",
        &["x"],
        &["a", "b"],
        &[attr_i("axis", 0), attr_ints("split", &[i64::MAX, 1], false)],
    );
    let s =
        skipped_of(rewrite(&single(12, sp, &["a", "b"], &[8]), &RewriteOptions::COREML).unwrap());
    assert_eq!(s.len(), 1);
    assert!(s[0].starts_with("Split 'big':"), "{s:?}");
    assert!(s[0].contains("overflow"), "{s:?}");
    // Opset 18 equal split of a dimension near i64::MAX: ceil(dim / k) overflows.
    let sp = node(
        "Split",
        "eq",
        &["x"],
        &["a", "b"],
        &[attr_i("axis", 0), attr_i("num_outputs", 2)],
    );
    let s = skipped_of(
        rewrite(
            &single(18, sp, &["a", "b"], &[i64::MAX]),
            &RewriteOptions::ALL,
        )
        .unwrap(),
    );
    assert!(
        s[0].starts_with("Split 'eq':") && s[0].contains("overflow"),
        "{s:?}"
    );
    // Flatten(axis=3) whose leading dimensions multiply past i64::MAX.
    let f = node("Flatten", "f", &["x"], &["y"], &[attr_i("axis", 3)]);
    let s = skipped_of(
        rewrite(
            &single(13, f, &["y"], &[i64::MAX, 2, 2, 5]),
            &RewriteOptions::ALL,
        )
        .unwrap(),
    );
    assert!(
        s[0].starts_with("Flatten 'f':") && s[0].contains("overflow"),
        "{s:?}"
    );
    // The same shapes without the overflow still rewrite (the guard is not over-eager).
    let f = node("Flatten", "f", &["x"], &["y"], &[attr_i("axis", 3)]);
    assert!(matches!(
        rewrite(&single(13, f, &["y"], &[3, 2, 2, 5]), &RewriteOptions::ALL).unwrap(),
        Outcome::Rewritten(_)
    ));
}

#[test]
fn flatten_becomes_reshape() {
    let case = |axis: Option<i64>, dims: &[i64]| {
        let attrs: Vec<_> = axis.map(|a| attr_i("axis", a)).into_iter().collect();
        let f = node("Flatten", "f", &["x"], &["y"], &attrs);
        rewrite(&single(13, f, &["y"], dims), &RewriteOptions::ALL).unwrap()
    };
    let shape_of = |o: Outcome| match o {
        Outcome::Rewritten(r) => {
            let v = view(&r.bytes);
            assert_eq!(v.ops(), ["Reshape"]);
            assert_eq!(v.nodes[0].1[0], "x");
            assert_eq!(v.nodes[0].2, ["y"]);
            v.i64s_of(&v.nodes[0].1[1])
        }
        o => panic!("{o:?}"),
    };
    assert_eq!(shape_of(case(None, &[-1, 3, 4])), [0, -1]);
    let f = node("Flatten", "f", &["x"], &["y"], &[]);
    assert!(matches!(
        rewrite(&single(13, f, &["y"], &[1, 4]), &RewriteOptions::COREML).unwrap(),
        Outcome::Unchanged { .. }
    ));
    assert_eq!(shape_of(case(Some(0), &[-1, 3])), [1, -1]);
    assert_eq!(shape_of(case(Some(2), &[2, 3, 4, 5])), [6, -1]);
    assert_eq!(shape_of(case(Some(-1), &[2, 3, 4])), [6, -1]);
    assert_eq!(shape_of(case(Some(-2), &[-1, 3, 4])), [0, -1]);
    match case(Some(2), &[-1, 3, 4]) {
        Outcome::Unchanged { skipped } => assert!(skipped[0].contains("static leading")),
        o => panic!("{o:?}"),
    }
}

#[test]
fn external_data_is_left_alone() {
    let ext = msg(|w| {
        w.int(TENSOR_DIMS, 2);
        w.int(TENSOR_DATA_TYPE, i64::from(DT_FLOAT));
        w.string(TENSOR_NAME, "w");
        let e = msg(|e| {
            e.string(ENTRY_KEY, "location");
            e.string(ENTRY_VALUE, "weights.bin");
        });
        w.bytes(TENSOR_EXTERNAL_DATA, &e);
        w.int(TENSOR_DATA_LOCATION, 1);
    });
    let g = G {
        nodes: vec![node("HardSigmoid", "hs", &["x"], &["y"], &[])],
        inits: vec![ext],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[2]))],
        ..G::default()
    };
    assert!(matches!(
        rewrite(&model(13, &g, &[]), &RewriteOptions::ALL).unwrap(),
        Outcome::ExternalData
    ));
}

#[test]
fn names_never_collide_and_other_domains_are_ignored() {
    let g = G {
        nodes: vec![
            node(
                "Relu",
                "bop_rewrite/const_0",
                &["x"],
                &["bop_rewrite/const_0"],
                &[],
            ),
            node("HardSigmoid", "hs", &["bop_rewrite/const_0"], &["y"], &[]),
            msg(|w| {
                w.string(NODE_INPUT, "y");
                w.string(NODE_OUTPUT, "z");
                w.string(NODE_OP_TYPE, "HardSigmoid");
                w.string(NODE_DOMAIN, "com.example");
            }),
        ],
        inputs: vec![value_info("x", DT_FLOAT, Some(&[2]))],
        ..G::default()
    };
    let r = rewritten(&model(13, &g, &[]), &RewriteOptions::ALL);
    assert_eq!(
        r.counts.get("HardSigmoid"),
        Some(&1),
        "custom domain untouched"
    );
    let v = view(&r.bytes);
    assert_eq!(v.ops(), ["Relu", "Mul", "Add", "Clip", "HardSigmoid"]);
    assert!(!v.inits.contains_key("bop_rewrite/const_0"));
    assert!(v.inits.contains_key("bop_rewrite/const_0_1"));
}

#[test]
fn rewrite_cached_writes_once_and_keeps_the_source() {
    let dir = crate::test_dirs::TempDir::new("onnx-rewrite-test");
    let src = dir.join("tiny.onnx");
    let m = single(
        12,
        node("HardSigmoid", "hs", &["x"], &["y"], &[]),
        &["y"],
        &[2],
    );
    std::fs::write(&src, &m).unwrap();
    let cache = dir.join("cache").join("coreml");
    let first = rewrite_cached(&src, &cache, &RewriteOptions::COREML).unwrap();
    let Cached::Rewritten {
        path,
        created,
        counts,
        ..
    } = first
    else {
        panic!("{first:?}")
    };
    assert!(created);
    assert_eq!(counts.get("HardSigmoid"), Some(&1));
    assert_eq!(path, cache.join(cache_file_name(&src, &sha256_hex(&m))));
    assert!(
        path.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("tiny-")
    );
    assert_eq!(std::fs::read(&src).unwrap(), m, "source untouched");
    let written = std::fs::read(&path).unwrap();
    assert_eq!(view(&written).ops(), ["Mul", "Add", "Clip"]);
    let again = rewrite_cached(&src, &cache, &RewriteOptions::COREML).unwrap();
    assert!(matches!(again, Cached::Rewritten { created: false, path: ref p, .. } if *p == path));
    // No temporary files left behind.
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 1);
    // A planted or corrupted file at the cache path is not trusted: it is replaced by the
    // real rewrite (BE-04).
    std::fs::write(&path, b"not the rewrite").unwrap();
    let replaced = rewrite_cached(&src, &cache, &RewriteOptions::COREML).unwrap();
    assert!(
        matches!(replaced, Cached::Rewritten { created: true, path: ref p, .. } if *p == path),
        "{replaced:?}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), written);
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 1);
    // A model with nothing to do is not copied.
    let plain = dir.join("plain.onnx");
    std::fs::write(
        &plain,
        single(12, node("Relu", "r", &["x"], &["y"], &[]), &["y"], &[2]),
    )
    .unwrap();
    assert!(matches!(
        rewrite_cached(&plain, &cache, &RewriteOptions::COREML).unwrap(),
        Cached::Original { .. }
    ));
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 1);
}

#[test]
fn rewrite_file_keeps_the_rewrite_in_memory() {
    let dir = crate::test_dirs::TempDir::new("onnx-rewrite-mem");
    let src = dir.join("fold.onnx");
    let m = single(
        12,
        node("HardSwish", "hs", &["x"], &["y"], &[]),
        &["y"],
        &[2],
    );
    std::fs::write(&src, &m).unwrap();
    let Outcome::Rewritten(r) = rewrite_file(&src, &RewriteOptions::COREML).unwrap() else {
        panic!("not rewritten")
    };
    let Outcome::Rewritten(want) = rewrite(&m, &RewriteOptions::COREML).unwrap() else {
        panic!("not rewritten")
    };
    assert_eq!(r.bytes, want.bytes, "the same rewrite as the cached one");
    let names: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(names, ["fold.onnx"], "nothing written beside the model");
    // Over the limit: the original, unread.
    let (o, sha) = rewrite_file_capped(&src, &RewriteOptions::COREML, 1).unwrap();
    assert!(matches!(o, Outcome::Unchanged { .. }) && sha.is_empty());
}

#[test]
fn garbage_is_an_error() {
    assert!(rewrite(b"not a model at all \xff\xff", &RewriteOptions::COREML).is_err());
    assert!(rewrite(&[], &RewriteOptions::COREML).is_err(), "no graph");
}

/// Outputs of the rewrite before the lazy tensor parsing (BE-06), pinned: the change must
/// not alter a single byte. Update only together with `REWRITER_VERSION`.
#[test]
fn golden_outputs_are_unchanged() {
    let pinned: &[(&str, &str)] = &[
        ("hs12", "R a77a31b4d2d8c1bf HardSigmoid x1 "),
        ("hs10", "R 0a9aee423c9838d0 HardSigmoid x1 "),
        ("hs6", "U HardSigmoid '<unnamed>': opset 6 < 7"),
        ("hsw17", "R 4cde96fbab2c29d7 HardSwish x1 "),
        ("hsw-f16", "R 35f089f09ee885d3 HardSwish x1 "),
        ("hsw-f64", "R 85a4545f628bf961 HardSwish x1 "),
        ("mixed", "U HardSigmoid 'hs': element type of 'h' unknown"),
        (
            "f16-weights",
            "U HardSigmoid 'hs': element type of 't' unknown",
        ),
        ("split12", "R 9a4b08e172ad8a0c Split x1 "),
        ("split12-packed", "R 8c1f347779b8b1e1 Split x1 "),
        ("split9", "R 95443490b5fd1cff Split x1 "),
        ("split11-eq", "R 9502f3a31b50ae9a Split x1 "),
        (
            "split11-sym",
            "U Split 's': equal split of 'x' needs its shape along axis 1",
        ),
        ("split13-raw", "R d6daa6509ebd2e4d Split x1 "),
        ("split13-typed", "R d6daa6509ebd2e4d Split x1 "),
        ("split13-const", "R d6daa6509ebd2e4d Split x1 "),
        ("split13-i32raw", "R 749801136f54bde7 Split x1 "),
        ("split13-i32typed", "R 749801136f54bde7 Split x1 "),
        ("split13-kept", "R 63f3a2d80367542b Split x1 "),
        ("split13-value-ints", "R f958a38bdf4fe867 Split x1 "),
        ("split18", "R 01c86dfa6bb9794c Split x1 "),
        ("split18-vi", "R f50d5ff7cc9beb25 Split x1 "),
        ("flat-none", "R 928df603336106b6 Flatten x1 "),
        ("flat0", "R f20b1485b1607b9b Flatten x1 "),
        ("flat2", "R dac212c2474a4045 Flatten x1 "),
        ("flat-1", "R fd01ba03dadb06c9 Flatten x1 "),
        (
            "flat2-sym",
            "U Flatten 'f': axis > 1 needs static leading dimensions",
        ),
        ("unknown-fields", "R fa1940d0e11b2b78 HardSigmoid x1 "),
        ("names", "R be84ea42ab2c6f2f HardSigmoid x1 "),
        ("external", "E"),
    ];
    let got: Vec<(&str, String)> = golden_corpus()
        .into_iter()
        .map(|(label, m, opts)| (label, outcome_digest(&rewrite(&m, &opts).unwrap())))
        .collect();
    assert_eq!(got.len(), pinned.len());
    for ((label, d), (pl, pd)) in got.iter().zip(pinned) {
        assert_eq!((*label, d.as_str()), (*pl, *pd));
    }
}

/// BE-06: weight tensors are scanned, not split into stored fields (before: 1,048,612
/// stored `Field`s, ~40 MB, for this model), and the output is byte-identical to the rewrite
/// before the change (length and digest pinned from the eager parser).
#[test]
fn big_initializers_are_not_materialized() {
    let (stored, r) = stored_fields(&big_model(true));
    let (without, _) = stored_fields(&big_model(false));
    // Each initializer costs only its own graph-level field.
    assert_eq!(
        stored,
        without + 2,
        "stored {stored}, without weights {without}"
    );
    assert!(stored < 64, "{stored}");
    assert_eq!(r.bytes.len(), 110_101_002);
    assert_eq!(
        sha256_hex(&r.bytes),
        "c7b411a6d052a4fd95bcf7ca7465f23927270b603500acb14878e0965a615d63"
    );
}

#[test]
fn rewrite_size_limit() {
    assert_eq!(MAX_REWRITE_BYTES, 512 * 1024 * 1024);
    let dir = crate::test_dirs::TempDir::new("onnx-rewrite-cap");
    let src = dir.join("m.onnx");
    let m = single(
        12,
        node("HardSigmoid", "hs", &["x"], &["y"], &[]),
        &["y"],
        &[2],
    );
    std::fs::write(&src, &m).unwrap();
    let len = m.len() as u64;
    assert_eq!(read_capped(&src, len).unwrap().as_deref(), Some(&m[..]));
    assert_eq!(read_capped(&src, len - 1).unwrap(), None);
    let cache = dir.join("cache");
    // Over the limit: the original, nothing read into the cache.
    assert!(matches!(
        rewrite_cached_capped(&src, &cache, &RewriteOptions::COREML, len - 1).unwrap(),
        Cached::Original { ref skipped } if skipped.is_empty()
    ));
    assert!(!cache.exists());
    // At the limit: rewritten.
    assert!(matches!(
        rewrite_cached_capped(&src, &cache, &RewriteOptions::COREML, len).unwrap(),
        Cached::Rewritten { created: true, .. }
    ));
}

#[test]
fn file_equals_compares_in_chunks() {
    let dir = crate::test_dirs::TempDir::new("onnx-rewrite-eq");
    let p = dir.join("f");
    let data: Vec<u8> = (0..200_000u32).map(|i| (i % 251) as u8).collect();
    std::fs::write(&p, &data).unwrap();
    assert!(file_equals(&p, &data).unwrap());
    let mut other = data.clone();
    other[150_000] ^= 1;
    assert!(
        !file_equals(&p, &other).unwrap(),
        "difference in a later chunk"
    );
    assert!(!file_equals(&p, &data[..1000]).unwrap(), "length differs");
    assert!(file_equals(&dir.join("missing"), &data).is_err());
    std::fs::write(&p, b"").unwrap();
    assert!(file_equals(&p, b"").unwrap());
}

#[test]
fn cache_names() {
    let sha = "0123456789abcdef0123";
    assert_eq!(
        cache_file_name(Path::new("/m/IPcam-general.onnx"), sha),
        format!("IPcam-general-0123456789abcdef-v{REWRITER_VERSION}.onnx")
    );
}
