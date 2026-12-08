//! The glossary (`assets/glossary.js`, `PrismGlossary`) in `node`: every entry is one plain
//! sentence, and every key a template names through the `term` macro (`templates/ui_macros.html`)
//! or the Review page's `termChip` (`assets/review.js`) has an entry (a missing one would open an
//! empty bubble).
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{asset, have_node, run_node_ok};
use std::path::Path;

const DRIVER: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const G = vm.runInContext('PrismGlossary', ctx);
const used = JSON.parse(process.argv[3]);
assert.ok(used.length > 0, 'the templates name terms');
for (const [k, v] of Object.entries(G.TERMS)) {
  assert.ok(/^\S.*\S[.]$/.test(v), k + ': a sentence ending in a full stop: ' + v);
  assert.ok(!/[.!?]\s+\S/.test(v), k + ': one sentence: ' + v);
  assert.strictEqual(G.text(k), v);
}
for (const k of used) assert.ok(G.text(k), 'no glossary entry for "' + k + '"');
assert.strictEqual(G.text('toString'), '', 'only its own keys');
assert.strictEqual(G.text('nope'), '');
console.log('ok');
"#;

/// The keys of every `term("<key>")` call in the templates, and of every `termChip` in review.js.
fn template_terms() -> Vec<String> {
    fn walk(dir: &Path, out: &mut Vec<String>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "html") {
                let text = std::fs::read_to_string(&p).unwrap();
                for part in text.split("term(\"").skip(1) {
                    out.push(part.split('"').next().unwrap().to_string());
                }
            }
        }
    }
    let mut out = Vec::new();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    walk(&root.join("templates"), &mut out);
    // The Review page's chips name their key third, as a literal: `termChip(tone, text, 'key', at)`
    // (review.js). A key that is no literal could not be checked: it fails here.
    let review = std::fs::read_to_string(root.join("assets").join("review.js")).unwrap();
    for (at, _) in review.match_indices("termChip(") {
        if review[..at].ends_with("function ") {
            continue;
        }
        // The arguments at the call's own depth, up to its closing parenthesis (quotes kept whole).
        let mut args = vec![String::new()];
        let (mut depth, mut quote, mut escaped) = (0, None, false);
        for c in review[at + "termChip(".len()..].chars() {
            match (quote, c) {
                _ if escaped => escaped = false,
                (Some(_), '\\') => escaped = true,
                (Some(q), _) if c == q => quote = None,
                (Some(_), _) => {}
                (None, '\'' | '"') => quote = Some(c),
                (None, '(' | '[' | '{') => depth += 1,
                (None, ')') if depth == 0 => break,
                (None, ')' | ']' | '}') => depth -= 1,
                (None, ',') if depth == 0 => {
                    args.push(String::new());
                    continue;
                }
                _ => {}
            }
            args.last_mut().unwrap().push(c);
        }
        let key = args.get(2).map(|a| a.trim()).unwrap_or("");
        let literal = key.len() >= 2 && key.starts_with('\'') && key.ends_with('\'');
        assert!(
            literal,
            "review.js termChip(...) at byte {at} names its key with no literal: {args:?}"
        );
        out.push(key[1..key.len() - 1].to_string());
    }
    out.sort();
    out.dedup();
    out
}

#[test]
fn every_term_is_one_sentence_and_every_named_term_is_there() {
    if !have_node() {
        return;
    }
    let used = serde_json::to_string(&template_terms()).unwrap();
    run_node_ok(
        DRIVER,
        &[
            asset("glossary.js").as_os_str(),
            std::ffi::OsStr::new(&used),
        ],
    );
}
