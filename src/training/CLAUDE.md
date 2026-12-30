# src/training: jobs, dataset assembly, training runs, auto-label, import, dataset check

Rules: `docs/ARCHITECTURE.md` "Training", "Import and auto-label", "Dataset check (Refine)", "Data safety". Read them
first.

- `runs.json` / `tasks.json` have one owner, the queue holding `.queue.lock`; runs are never dropped; a failed run's
  checkpoints in `work` (the retry checkpoint) are never deleted automatically (only `job::FAILED_RUN_SCRATCH`).
- The dataset check writes only `LabelFile.refine`; SAM 3 boxes never triage `accept`; held-out and validation are
  whole camera days (single frames only as a warned fallback for a dataset too small for that). Python twins
  (`Convergence`) stay equal to `scripts/train_model.py` (parity tests).
