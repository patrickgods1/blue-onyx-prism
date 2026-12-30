# src/resources: pinned downloads, staged updates, model export

Rules: `docs/ARCHITECTURE.md` "Resources and downloads", "Model export", "Runtimes and libraries". Read them first.

- Pins, URLs, SHA-256 and sizes live in `catalog/`; change them only in reviewed commits. `extract` runs nothing.
- `export/` is the only code that runs downloaded programs: user-triggered only, never by `auto_download`. The
  training environment it builds (`export/train.rs`) runs the training area's jobs, which a person starts too.
- The Hugging Face token is never logged, returned by a route or passed to Python (`hf_token.rs`).
