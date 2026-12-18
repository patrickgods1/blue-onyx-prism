# scripts: install scripts, embedded Python, docs and CI tools

Rules: `docs/ARCHITECTURE.md` "Packaging and services" (install scripts), "Model export" and "Training" (Python).
Read them first.

- `data_folder.ps1` / `install_service.ps1` run as administrator: their link and ACL checks fail closed.
- `export_model.py`, `train_model.py`, `import_footage.py` and `autolabel.py` are embedded in the binary
  (`include_str!`) and run as child processes with `BOP_PARENT_PIPE=1` ("Child processes and stopping"); their twins
  (`Convergence`, COCO tables) have parity tests. `ci/`, `docs/` and `research/` are tools, not shipped. Regenerate
  `model-export/locks/` only with `gen_locks.sh` / `gen_train_locks.sh`.
