# src/collect: the collector, labels and the Review queue

Rules: `docs/ARCHITECTURE.md` "Collector", "Data safety", "Review labels", "Overlap suggestions". Read them first.

- One label write path: `labels::update` under `<dataset root>/.labels.lock`; every `index.jsonl` writer takes
  `.index.lock`. Frames with a human decision or boxes awaiting review are never pruned (`labels::is_protected`).
- Twins: `assets/review-rules.js` and its Rust twins stay equal (`tests/it/js_rules.rs`); `queue::build` and the index
  must agree (`index/tests.rs`). Frozen fixture `tests/data/overlaps_parity.json`: never edit it.
