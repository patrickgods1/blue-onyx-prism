# src/backend: runtimes, devices, load plans

Rules: `docs/ARCHITECTURE.md` "Backend" and "Runtimes and libraries". Read them first.

- The only place `unsafe` is allowed; every block has a `// SAFETY:` comment. All `ort` crate calls stay in `ort.rs`;
  never add an `ort` `api-NN` feature above the oldest pinned flavor.
- Elevated runs: every runtime load or tool start passes the load guard (`load_guard.rs`); a NoRuntime command never
  loads a runtime.
