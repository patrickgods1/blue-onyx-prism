# Collector near-duplicate measurements (2026-11)

How often the dataset collector's near-duplicate rules drop a frame that holds an object its look-alike
lacks, and how many repeats they keep, measured on reviewed frames. The rules and how to set them are
in [Collecting frames](../training/collect.md#near-duplicates).

- **Date**: the source gives no date; the commits that added the block test and this evaluation
  (`2d6815c`, `aaa2c7e`) are dated 2026-11-20.
- **Hardware and version**: the source names neither.
- **Data**: one review folder of 3,598 reviewed frames, 592 of them imported footage.
- **How it was measured**: `tests/it/dedup_eval.rs`, `#[ignore]`d; it runs only with
  `BOP_DEDUP_EVAL_DIR`, reads a review folder and writes `report.md` / `report.json` elsewhere.
  - Pairs: 2,087 pairs of one camera and scene within 10 minutes.
  - A pair is *different* when a training box of one frame has no same-object box at IoU 0.5 in the
    other (1,009 pairs), else a *duplicate* (1,078).
  - Missed-object rate = called duplicate though different.
  - Kept-repeat rate = called different though a duplicate.

## Results

| rule | missed (all) | missed (collected frames) | missed (imported footage) | kept repeats (all) | kept repeats (collected) |
|---|---|---|---|---|---|
| dHash <= 6 (`dhash` mode) | 55.5% (560/1009) | 3.5% (10/284) | 75.9% (550/725) | 37.2% | 62.3% |
| dHash <= 2 | 20.7% | 0% | 28.8% | 64.2% | 100% |
| dHash <= 6 and the sweep's best point (texture masking 1) | 6.1% (62/1009) | 0.7% (2/284) | 8.3% | 71.2% | 89.9% |
| `both` (dHash <= 6 and `COLLECTOR`) | 0% (0/1009) | 0% (0/284) | 0% (0/725) | 100% | 100% |

**Replay.** A replay of the keep logic over those frames in time order dropped:

- 451 of 3,598 with dHash <= 6 (173 of them holding an object their matching frame lacked);
- 177 with the texture-masked point (27);
- none with `both`.

So on these frames `both` keeps everything a rate limit lets through: expect more frames than with
`dhash` (bounded by the rate limits and the storm cap).

## Caveats

- The folder only holds frames the collector had already kept, so collected pairs had mostly passed
  dHash (its 3.5% there is low by construction); the imported footage, picked by scene change instead,
  shows the problem.
- No labelled object in these pairs was under 0.05% of the frame (the 30 x 30 px case is covered by
  unit tests only), and most objects were people.
- A "duplicate" by labels can still hold rain, insects, IR flicker, foliage or the clock overlay, which
  no pixel test tells from a small animal.
- The thresholds should be checked on live frames: the sidecars' `dedup` field is there for that.

## Related

- [Collecting frames](../training/collect.md)
- [Sidecar JSON](../reference/file-formats.md#sidecar-json-version-1) (the `dedup` field)
