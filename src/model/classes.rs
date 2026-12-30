//! Class-name loading from YAML label files.
//!
//! A classes file can be any file a config names, and what goes wrong with it reaches pages and
//! logs: an error says where the problem is (line, or the entry counted from 1) and never repeats
//! what the file holds, which is why the YAML parser's own message is not kept ([`parse_yaml`]).

use std::path::Path;

use anyhow::{Context, Result};
use serde_yaml_ng::Value;

/// Largest class index accepted in an index map (`names: {0: person, ...}`).
pub const MAX_CLASS_MAP_INDEX: u64 = 65_535;

/// Load class names from a YAML file. Accepted forms:
/// - `NAMES:` / `names:` as a list (`- person`),
/// - `names:` as an index map (`{0: person, 1: bicycle}`, Ultralytics `metadata.yaml`), sorted by
///   key; the key is the class id, so gaps are filled with `class_{i}` (keys above
///   [`MAX_CLASS_MAP_INDEX`] and duplicate keys are rejected),
/// - a bare top-level list.
pub fn load_class_names(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading class names from {}", path.display()))?;
    parse_class_names(&text).with_context(|| format!("parsing class names in {}", path.display()))
}

/// `text` as YAML. The parser's message quotes the text (a repeated key, an unknown tag), so only
/// its position is kept.
pub fn parse_yaml(text: &str) -> Result<Value> {
    serde_yaml_ng::from_str(text).map_err(|e| match e.location() {
        Some(l) => anyhow::anyhow!("invalid YAML at line {} column {}", l.line(), l.column()),
        None => anyhow::anyhow!("invalid YAML"),
    })
}

/// Parse class names from YAML text (see [`load_class_names`]).
pub fn parse_class_names(text: &str) -> Result<Vec<String>> {
    let root = parse_yaml(text)?;
    let names = match &root {
        Value::Sequence(_) => &root,
        Value::Mapping(m) => m
            .get("NAMES")
            .or_else(|| m.get("names"))
            .or_else(|| m.get("Names"))
            .context("no `NAMES:` or `names:` key")?,
        _ => anyhow::bail!("expected a mapping with a `names` key or a list"),
    };
    match names {
        Value::Sequence(seq) => (1..)
            .zip(seq)
            .map(|(at, v)| scalar_to_string(at, v))
            .collect(),
        Value::Mapping(map) => {
            let mut pairs = (1usize..)
                .zip(map)
                .map(|(at, (k, v))| {
                    let idx = match k {
                        Value::Number(n) => n.as_u64(),
                        Value::String(s) => s.trim().parse::<u64>().ok(),
                        _ => None,
                    }
                    .with_context(|| {
                        format!("class map entry {at}: the key is not a non-negative integer")
                    })?;
                    if idx > MAX_CLASS_MAP_INDEX {
                        anyhow::bail!(
                            "class map entry {at}: the key is above the {MAX_CLASS_MAP_INDEX} limit"
                        );
                    }
                    Ok((idx, at, scalar_to_string(at, v)?))
                })
                .collect::<Result<Vec<_>>>()?;
            pairs.sort_by_key(|(i, at, _)| (*i, *at));
            // The key is the class id the model outputs: fill gaps (`{0: a, 1: b, 3: d}`) with
            // `class_{i}` so later names keep their index instead of shifting down.
            let len = pairs.last().map_or(0, |(i, _, _)| *i + 1);
            let len = usize::try_from(len).context("class map key does not fit in memory")?;
            let mut names: Vec<Option<String>> = vec![None; len];
            for (i, at, n) in pairs {
                let slot = usize::try_from(i).ok().and_then(|i| names.get_mut(i));
                match slot {
                    Some(Some(_)) => anyhow::bail!(
                        "class map entry {at}: its key appears twice; keep one name per class id"
                    ),
                    Some(slot) => *slot = Some(n),
                    None => anyhow::bail!("class map entry {at}: the key is out of range"),
                }
            }
            Ok(names
                .into_iter()
                .enumerate()
                .map(|(i, n)| n.unwrap_or_else(|| format!("class_{i}")))
                .collect())
        }
        _ => anyhow::bail!("`names` must be a list or an index map"),
    }
}

/// The class name `v`, entry `at` (from 1) of the list or map.
fn scalar_to_string(at: usize, v: &Value) -> Result<String> {
    Ok(match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => anyhow::bail!("class name {at} is not a scalar"),
    })
}

/// The 80 COCO class names bundled with the binary.
#[allow(
    clippy::expect_used,
    reason = "compile-time asset, parsed by the `coco` unit test"
)]
pub fn coco80() -> Vec<String> {
    parse_class_names(include_str!("../../assets/coco_classes.yaml"))
        .expect("bundled coco_classes.yaml is valid")
}

/// Class names: explicit `classes` path, else `<model stem>.yaml` beside the model, else COCO-80.
pub fn resolve_class_names(model_path: &Path, classes: Option<&Path>) -> Result<Vec<String>> {
    if let Some(p) = classes {
        return load_class_names(p)
            .with_context(|| format!("loading class names from {}", p.display()));
    }
    let sidecar = model_path.with_extension("yaml");
    if sidecar.is_file() {
        return load_class_names(&sidecar)
            .with_context(|| format!("loading class names from {}", sidecar.display()));
    }
    Ok(coco80())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_form() {
        let n = parse_class_names("NAMES:\n  - person\n  - car\n  - dog\n").unwrap();
        assert_eq!(n, ["person", "car", "dog"]);
        let n = parse_class_names("names: [a, b]\n").unwrap();
        assert_eq!(n, ["a", "b"]);
    }

    #[test]
    fn map_form() {
        let yaml =
            "description: x\nnames:\n  2: dog\n  0: person\n  1: bicycle\n  10: fire hydrant\n";
        let n = parse_class_names(yaml).unwrap();
        assert_eq!(n.len(), 11);
        assert_eq!(n[..3], ["person", "bicycle", "dog"]);
        assert_eq!(n[3], "class_3");
        assert_eq!(n[10], "fire hydrant");
        // PL-08: a gap keeps later ids on their own names.
        let n = parse_class_names("names: {0: person, 1: bicycle, 3: motorcycle}\n").unwrap();
        assert_eq!(n, ["person", "bicycle", "class_2", "motorcycle"]);
        // String keys count too; a key given twice is rejected.
        let n = parse_class_names("names: {'1': b, 0: a}\n").unwrap();
        assert_eq!(n, ["a", "b"]);
        let e = parse_class_names("names: {'1': b, 1: c}\n")
            .unwrap_err()
            .to_string();
        assert!(e.contains("appears twice"), "{e}");
    }

    #[test]
    fn from_file_and_errors() {
        let dir = crate::test_dirs::TempDir::new("classes");
        let p = dir.join("c.yaml");
        std::fs::write(&p, "names:\n  0: a\n  1: b\n").unwrap();
        assert_eq!(load_class_names(&p).unwrap(), ["a", "b"]);
        assert!(load_class_names(&dir.join("missing.yaml")).is_err());
        assert!(parse_class_names("other: 1\n").is_err());
        assert!(parse_class_names("names: 5\n").is_err());
        let e = parse_class_names("names:\n  0: a\n  99999999999: b\n")
            .unwrap_err()
            .to_string();
        assert!(e.contains("above the 65535 limit"), "{e}");
        assert!(!e.contains("99999999999"), "{e}");
        assert!(parse_class_names("names:\n  65535: a\n").is_ok());
    }

    /// Whatever the file holds, an error says where and what is wrong, never what stands there.
    #[test]
    fn class_file_errors_never_quote_the_file() {
        let dir = crate::test_dirs::TempDir::new("classes-quote");
        let p = dir.join("c.yaml");
        for text in [
            "s3cr3t: 1\ns3cr3t: 2\n",
            "a: {b: {s3cr3t: 1, s3cr3t: 2}}\n",
            "names: {s3cr3t: a}\n",
            "names: {-7734: a}\n",
            "names: {77349999: a}\n",
            "names: {7734: s3cr3t, '7734': b}\n",
            "names: s3cr3t\n",
            "names: !s3cr3t [a]\n",
            "names: [{token: s3cr3t}]\n",
            "names: {0: [s3cr3t]}\n",
            "names: {0: !s3cr3t a}\n",
            "names: *s3cr3t\n",
            "names: [a, s3cr3t\n",
            "s3cr3t: \"s3cr3t\n",
            "%s3cr3t\n--- a\n",
            "a: !!int s3cr3t\n",
            "<<: s3cr3t\nnames: 1\n",
            "password = s3cr3t\n",
        ] {
            std::fs::write(&p, text).unwrap();
            let e = load_class_names(&p).unwrap_err();
            for shown in [format!("{e:#}"), format!("{e:?}")] {
                assert!(
                    !shown.contains("s3cr3t") && !shown.contains("7734"),
                    "{text:?}: {shown}"
                );
            }
        }
        // Broken YAML still says where to look.
        let e = format!(
            "{:#}",
            parse_class_names("names:\n  - a\n  b: [\n").unwrap_err()
        );
        assert!(e.contains("line "), "{e}");
    }

    #[test]
    fn coco() {
        let n = coco80();
        assert_eq!(n.len(), 80);
        assert_eq!(n[0], "person");
        assert_eq!(n[2], "car");
    }

    #[test]
    fn sidecar_classes_absent_falls_back() {
        let dir = crate::test_dirs::TempDir::new("classes-sidecar");
        let names = resolve_class_names(&dir.join("m.onnx"), None).unwrap();
        assert_eq!(names, coco80());
    }
}
