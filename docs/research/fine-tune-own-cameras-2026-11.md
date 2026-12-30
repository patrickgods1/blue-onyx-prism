# Fine-tuning on one camera setup (2026-11)

What fine-tuning RF-DETR nano on one home's reviewed frames gained over the stock model, scored on camera days
the training never saw. These are the numbers behind the README's fine-tune chart. The steps that produce such
a model are in [the training guide](../training/README.md).

- **Date**: run 2026-11-23 (benchmark run `2026-11-23T00:10:20Z`; the stock model's `2026-11-23T00:08:48Z`).
- **Version**: blue-onyx-prism 0.2.0; ONNX Runtime 1.24.4 (CoreML flavor), OpenVINO 2026.4.1.
- **Device**: `ort:coreml` on an Apple M1 (both models, the same run).
- **Data**: one installation's own cameras: 318 held-out frames from 4 cameras (185 IR night, 133 day, all 4
  MP or larger), 1,176 labelled boxes (person 178, car 953, truck 34; bicycle, dog and cat a handful). The
  frames are the export's held-out split: whole camera days the model never trained on
  ([Split](../training/export.md#split)). Numbers only: the frames are private and are not published.
- **In-domain**: the held-out days come from the same cameras as the training days. This measures what
  fine-tuning does for the cameras it was trained on, not how it carries to other cameras.

## Result

Both models are RF-DETR nano at 384x384. The fine-tuned one was trained from the stock checkpoint on the same
installation's reviewed frames of other days. AP is averaged over the classes with at least 20 boxes (person,
car, truck); F1, precision and recall are at each model's own confidence threshold picked for F2 (stock 0.28,
fine-tuned 0.18).

| Metric | Stock RF-DETR nano | Fine-tuned | Change |
|---|---|---|---|
| AP50 | 0.628 | 0.909 | +0.281 |
| AP50-95 | 0.497 | 0.743 | +0.246 |
| F1 (F2-picked threshold) | 0.607 | 0.858 | +0.251 |
| Precision | 0.614 | 0.842 | +0.228 |
| Recall | 0.599 | 0.873 | +0.274 |
| Best F1 (its own threshold) | 0.641 (0.41) | 0.877 (0.24) | +0.236 |
| Person AP50 / recall | 0.618 / 0.669 | 0.847 / 0.820 | |
| Car AP50 / recall | 0.675 / 0.592 | 0.925 / 0.890 | |
| Truck AP50 / recall | 0.589 / 0.618 | 0.954 / 0.941 | |
| False boxes / missed boxes | 443 / 471 | 192 / 149 | |
| p50 latency per frame | 58 ms | 69 ms | |

- The fine-tuned model detects fewer classes (7 of the stock model's 10 scored here); the three averaged
  classes are in both.
- Dog and cat had 7 and 2 boxes: neither model found them, too few to say anything.
- The latency difference comes from the same run on the same device; both models have the same input size.

## Related

- [Training](../training/README.md): collect, review, export and train.
- [Benchmark](../guides/benchmark.md): the **Your cameras** set and held-out scoring.
