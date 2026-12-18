# Training on an Apple M1 (2026-10)

Smoke runs of every training family on Apple silicon (MPS), the effect of the class head initialization, a
speed and memory study of RF-DETR nano and YOLO26n, and export retries from failed runs, all on an Apple M1.
How a training run works and how to start one is in [the training runs guide](../training/train.md).

- **Dates**: not recorded. The text entered the docs on 2026-10-22 (the MPS smoke
  runs, the class head effect and the run through the service; that paragraph was reworded on 2026-11-06 when
  the Train area got its tabs), 2026-10-27 (the speed and memory study and the CLI runs) and 2026-11-05 (the
  export retries), by the commits that added it.
- **Hardware**: Apple M1 (16 GB for the speed and memory study), macOS.
- **Version**: PyTorch 2.14.0 (MPS); rfdetr 1.11.2 and Ultralytics 8.4.163 in the speed and memory study. The
  program version was not recorded.
- **Method**: per section below.

## Apple MPS smoke runs (M1, macOS, PyTorch 2.14.0, 1 epoch)

- **Method**: one 1-epoch run per family, 38 train / 10 val images; held-out AP50 on 12 frames, OpenVINO CPU.

| Run | Result | Wall time (38 train / 10 val images) |
|---|---|---|
| yolo26n, 640, batch 16 | trains, exports, ONNX Runtime check passes (top-20 diff 3.6e-8); held-out AP50 0.572 | ~13 s training; 58 s for the whole CLI run (environment reused, export, install, register, benchmark) |
| rfdetr-nano, 384, batch 4 | trains, exports through transformers (diff vs rfdetr's own model 2.8e-5 after the logit cut); AP50 0.167 | ~45 s (rfdetr trains multi-scale, up to 544 px) |
| rfdetr-base, 560, batch 4 | trains (multi-scale up to 840 px, about 1 min per batch of 4), exports with its patch-14 position embeddings interpolated (diff 3.7e-6); AP50 0.695 | ~31 min: base and large are impractical on an M1 |
| rt-detrv2-s, 640, batch 8 | trains, exports (diff 2.5e-6); AP50 0.719 | ~30 s |
| dfine-s, 640, batch 4 | **fails** in the backward pass on MPS: `RuntimeError: mat2 must be a matrix`, also with `PYTORCH_ENABLE_MPS_FALLBACK=1`. The same run passes on the CPU (`--device cpu`), so it is an MPS kernel issue | - |

So on Apple silicon YOLO, RF-DETR and RT-DETRv2 are offered and D-FINE is CUDA-only.

## Class head initialization

Effect on the 1-epoch smoke runs (held-out AP50 on 12 frames, OpenVINO CPU), without -> with the head init:
yolo26n 0.000 -> 0.572, rfdetr-nano 0.000 -> 0.167, rt-detrv2-s 0.054 -> 0.719. (A 30-epoch yolo26n run
without the head init still had AP50 0.000 on the held-out frames: its fresh head scored everything below
0.01.)

## A run through the service

Through the service (Train tab form, `POST /train/train/queue`): a 1-epoch yolo26n run took 14 s end to end
with the environment and weights in place, was added to the config (applied live) and benchmarked by the
service's benchmark runner (held-out AP50 0.572, 92 ms p50 on OpenVINO CPU); **night model of** IPcam-general
then set `night_model`, loaded the model, and `/v1/vision/custom/<name>` answered with the trained classes (a
dog at 0.91, cars at 0.92 / 0.90).

## Speed and memory on an M1 (measured)

- **Hardware and version**: Apple M1, 16 GB, macOS, PyTorch 2.14.0 (MPS), rfdetr 1.11.2, Ultralytics 8.4.163.
- **Data**: the dataset of run `20261027-071956-7f1c` (148 training, 17 validation images, 17 classes).
- **Method**: `train_model.py` run directly for 2-3 epochs (`img_s` and `mem_gb` from its epoch events; epoch
  time includes the validation). One run per row; repeats of the baseline varied by about 4% in `img_s`.

| Change (RF-DETR nano, 384, batch 4) | Epoch time | `img_s` (epoch 1 / 2) | Peak `mem_gb` (epoch 1 / 2) | Adopted |
|---|---|---|---|---|
| Baseline: workers 0, multi-scale on, fp16 AMP | 86-90 s | 1.90-1.95 / 1.84-1.86 | 6.5 / 8.0-9.0 | - |
| 2 data loader workers (`spawn`, persistent) | 85-91 s | 1.96 / 1.94 | 6.5 / 9.0 | no: within noise (GPU-bound) |
| 4 workers | 85-93 s | 1.95 / 1.94 | 6.5 / 8.0 | no |
| Multi-scale off (384 px only) | 84 s | 1.98 / 1.98 | 3.9 / 3.8 | as `auto` when batch 4 does not fit |
| AMP off (fp32) | 88 s | 1.92 / 1.88 | 7.5 / 9.9 | no: no faster, more memory |
| AMP bf16 | - | - | - | n/a: rfdetr keeps fp16 on MPS (warns) |
| No `gc.collect()` + `empty_cache()` after validation | 87-89 s | 1.94 / 1.86 | 6.5 / 9.2 | kept the release on MPS (0.2-1.2 GB lower in epoch 2, same speed); CUDA skips it (its caching allocator reuses the blocks, so emptying it every epoch only costs the next epoch's allocations) |
| Batch 16 (the failed run's), MPS cap 1.0 | - | - | out of memory after 52 s | the cap: fails fast instead of swapping 35 min |
| Batch 8, MPS cap 1.0 | 86 s (through the CLI) | 1.97 | 11.4 (one run ran out of memory after 87 s) | batch 4 suggested |

| Change (YOLO26n, 640, batch 16) | Epoch time (epochs 2-3) | `img_s` | Peak `mem_gb` | Adopted |
|---|---|---|---|---|
| Baseline: no image cache | 15.8 s | 11.0 | 5.4 | - |
| `cache="ram"` (0.17 GB for 148 images) | 14.7-14.9 s | 11.5 | 5.4 | yes: `--cache auto` when the decoded set fits a quarter of the free RAM |
| 2 workers | 15.7 s | 11.0 | 5.4 | n/a: Ultralytics uses no workers on MPS |

Through the CLI (`train run --model rfdetr-nano --batch 16 --epochs 1`, debug build): out of memory at batch
16 after about a minute, retried at batch 8, trained (11.4 GB peak, 1.97 img/s, mAP50-95 0.71) and exported:
2 min 48 s in total, against 35 min of swapping and a failure before.
`train run --model rt-detrv2-s --epochs 2`: the detection evaluation added mAP 0.58 / 0.68, F2 0.62 / 0.82,
2.3-2.5 img/s, 7.1 GB.

## Export retries from failed runs

- **Method**: a 16-frame set, 2 epochs; each family once with a failed export and once with `kill -9` during
  training.

YOLO26n, RF-DETR nano and RT-DETRv2 S each exported after a failed export and after `kill -9` during training
(RF-DETR from `checkpoint_best_ema.pth`), in 3 to 7 s. D-FINE has not been run: it trains on CUDA only.

## Related

- [Training runs](../training/train.md): families, estimates, the stages of a run, Retry export
- [Training memory and convergence (2026-11)](training-memory-and-convergence-2026-11.md): the GTX 1070 Ti box
