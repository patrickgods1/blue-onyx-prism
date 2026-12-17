# Model speed and accuracy on an Apple M1 (2026-12)

Five catalog models on every device an Apple M1 runs, scored on two public image sets. These are the numbers
behind the README's speed and accuracy charts. To measure your own machine, see
[Benchmark](../guides/benchmark.md).

- **Date**: 2026-12-17 (`benchmark.json` timestamp `2026-12-17T15:52:49Z`).
- **Version**: blue-onyx-prism 0.3.0 before its release (a release build of commit `133f7e4`, whose code
  differs from `main` at `24fb419` only in help texts, comments and packaging paths); OpenVINO 2026.5.0; ONNX
  Runtime 1.24.4 (CoreML flavor).
- **Device**: Apple M1, 8 cores, 16 GB, macOS. Devices: `ort:coreml` (Apple GPU and Neural Engine),
  `openvino:cpu`, `ort:cpu`. The CPU devices ran at below-normal priority (the benchmark's default), on an
  otherwise idle machine.
- **Data**: the built-in sets `coco-cctv` (180 COCO val2017 images of CCTV classes) and `exdark-night` (160
  low-light images), every image, one timed run per image after the warm-up. Licences:
  [Benchmark image sets](../reference/bench-images.md).
- **Command**:
  `blue-onyx-prism benchmark --all-devices --dataset coco-cctv --dataset exdark-night --report r.html`, on a
  fresh install holding only these catalog models.

## Speed

p50 time per image over all 340 images, from the JPEG to the answer (decode, preprocess, inference,
postprocess), one request at a time. Throughput is the benchmark's pipelined images per second.

| Model | Input | `ort:coreml` p50 / p95 ms | `openvino:cpu` p50 / p95 ms | `ort:cpu` p50 / p95 ms | `ort:coreml` images/s |
|---|---|---|---|---|---|
| IPcam-general (YOLOv5) | 640x640 | 23.8 / 28.0 | 41.8 / 44.1 | 83.4 / 85.7 | 50.4 |
| D-FINE-S | 640x640 | 49.6 / 53.1 | 91.2 / 94.3 | 140.4 / 143.4 | 21.4 |
| RF-DETR nano | 384x384 | 53.4 / 56.0 | 90.0 / 91.5 | 130.0 / 132.1 | 20.1 |
| RT-DETRv2-S | 640x640 | 66.4 / 74.2 | 111.2 / 113.8 | 259.1 / 262.2 | 16.0 |
| RF-DETR small | 512x512 | 89.1 / 93.3 | 151.3 / 163.6 | 232.9 / 255.6 | 11.8 |

- Every device's detections agreed with the `openvino:cpu` reference, so the benchmark recommends `ort:coreml`
  for each model.
- The first load compiles the model for CoreML: 50 s for RF-DETR nano and small, 10-12 s for RT-DETRv2-S and
  D-FINE-S, under 1 s for IPcam-general. Later starts read the compiled model from the cache.

## Accuracy

On `ort:coreml`. AP is averaged over the classes with at least 20 boxes in the set; IPcam-general detects
person and vehicle only and is scored on those two, so its numbers are not directly comparable with the
others. The CPU devices score within 0.005 AP50 of these.

| Model | COCO-CCTV AP50 | COCO-CCTV AP50-95 | ExDark-night AP50 | ExDark-night AP50-95 | Both sets AP50 |
|---|---|---|---|---|---|
| IPcam-general | 0.637 | 0.412 | 0.597 | 0.331 | 0.612 |
| D-FINE-S | 0.764 | 0.576 | 0.699 | 0.373 | 0.723 |
| RF-DETR nano | 0.760 | 0.556 | 0.709 | 0.384 | 0.728 |
| RT-DETRv2-S | 0.752 | 0.550 | 0.650 | 0.353 | 0.698 |
| RF-DETR small | 0.796 | 0.599 | 0.732 | 0.393 | 0.753 |

The benchmark's comparison (goal F1, each model at its cross-validated confidence, both sets): RF-DETR small
first (F1 0.728 ± 0.033); D-FINE-S, RT-DETRv2-S and RF-DETR nano in the next group (0.691 to 0.709, not
clearly different from each other); IPcam-general last (0.650, with 34.9 false alerts per 100 empty frames
against 1.2 to 4.7 for the others).

## Related

- [Benchmark](../guides/benchmark.md): run this on your own machine and cameras.
- [Devices](../guides/devices.md): what each device option is.
- [Models](../guides/models.md): the catalog models and their licences.
