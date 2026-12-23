# Night / IR detection

The settings that reduce night and infrared false positives (rocks, plants, statues reported as
`person`): night thresholds and filters, image enhancement, a night model, and a verifier that
re-checks night person boxes. For anyone whose cameras raise false alerts after dark.

## Quick path

1. Check what scene your frames get: the per-request debug log says `scene=`
   ([How a frame is classified](#how-a-frame-is-classified)).
2. Turn on the night rules ([Suggested starting point](#suggested-starting-point)).
3. For cameras with false positives that come back in the same place, turn on `static_suppression`
   ([Settings](#settings)).
4. If person false positives remain, add a verifier in frame mode
   ([Verifier cascade](#verifier-cascade-verify)).
5. For IR cameras that watch for animals, consider a `night_model`
   ([Night model candidates](#night-model-candidates)).
6. Measure the result on night frames with `benchmark --served`
   ([Benchmark sets](#benchmark-sets)).

## How a frame is classified

Every request gets a scene from a 64x64 sample of the decoded frame (`src/image_stats.rs`):

| Scene | Rule |
|---|---|
| `ir` | Monochrome: colour spread or tint-fit residual below 3/255. This catches gray IR frames and green- or white-balance-tinted ones, even when IR lighting makes them bright. A frame of exactly flat brightness (e.g. a solid "no video" screen) is IR only when it is gray. |
| `night` | Colour frame with mean BT.601 luma below 50. |
| `day` | Everything else. |

The scene appears in the per-request debug log (`scene=`, `luma=`, `chroma=`). The night thresholds
(`night_confidence_threshold`, `night_label_thresholds`) apply to `night` and `ir` frames only; the
other filters apply to every scene, except an overlap rule with `"night_only": true`
(`model::filters`).

## Suggested starting point

From the measurements ([Measured](#measured)):

- Keep the main model.
- Set the night threshold `night_label_thresholds: {"person": 0.6}` (night and IR frames only), and the rules
  `person_aspect: [0.2, 0.9]` and drop `person` overlapping `potted plant`. **These two rules act by day too**:
  a person lying, sitting or crouching is wider than a standing one, and `person_aspect` can lose them in
  daylight.
- Enable `static_suppression` for cameras with recurring false positives.
- Leave preprocessing off.

In the config file (globally, or in one model's entry):

```json
"night_label_thresholds": {"person": 0.6},
"person_aspect": [0.2, 0.9],
"suppress_overlaps": [{"drop": "person", "if_overlaps": "potted plant"}],
"static_suppression": {"enabled": true}
```

`person_aspect`, `suppress_overlaps` and `static_suppression` act on day frames too. Add `"night_only": true`
to an overlap rule to keep it to night and IR frames; the other two have no such switch.

## Settings

All of these are off by default. They apply live (no restart) and can be set globally or per model;
the per-model value wins. The exact keys, their fields and defaults are in
[the config reference](../reference/config.md#the-config-file) (global keys) and
[Model entries](../reference/config.md#model-entries).

- **Night thresholds:**
  - `night_confidence_threshold`: the minimum confidence for every label on night and IR frames.
  - `label_thresholds` / `night_label_thresholds`: per-label minimums, e.g. `{"person": 0.6}`.
- **Shape rules:**
  - `person_aspect: [min, max]` checks a person box's width / height, by day too; a standing person is tall, one who
    lies, sits or crouches is not.
  - `min_box_area_frac` drops tiny boxes.
- **`suppress_overlaps`:** drops a box that overlaps another label, e.g. a `person` box on a
  `potted plant`. Use this instead of Blue Iris "to cancel" labels, which cancel the whole alert.
- **`static_suppression`:** a box that sits in exactly the same place across many requests from one
  camera is treated as background and suppressed.
  - The camera is identified from the upload's file name without its timestamp (else the model and
    frame size), together with the client's address group (`static_memory::memory_key`).
  - A person who stands still for the whole window is suppressed too, so it stays opt-in.
- **`preprocess` / `night_preprocess`:** `none | grayscale | gamma:<g> | clahe[:clip,tiles]`. The
  night variant replaces `preprocess` on night and IR frames.
- **`night_threshold`** (per model): the same model answers night and IR frames with another
  confidence threshold, lower or higher than its day threshold or device profile
  (`night_confidence_threshold` can only raise it). On the Config page: Night model column,
  *same model, night threshold*. A request's `min_confidence` still wins.
- **`night_model`:** night and IR frames are handed, already decoded, to another configured model.
  If that model is not available, the frame runs on the original model.
  - Metrics: `night_model_routed_total` and `night_model_fallback_total{reason}`.
  - Suppressed boxes are counted in `detections_suppressed_total{reason}`.

The Config page's **Night / IR** fieldset holds the night threshold, the person night threshold,
person aspect, the person / potted plant overlap rule and static suppression on/off; the Models card's
**Night model** column holds `night_model` and `night_threshold`. The rest are set in the config file
or the Models JSON. The metrics are listed in [the metrics reference](../reference/metrics.md).

## Verifier cascade (`verify`)

`verify: {"model": "yolo26s"}` re-checks the primary's night `person` boxes with a second model before
replying. A good first setting, from the measurements, is frame mode with a lower verifier
threshold:

```json
"verify": {"model": "yolo26s", "mode": "frame", "min_confidence": 0.3}
```

How it works:

- **Crop mode (the default):** each candidate box is padded by 20% and sent as a crop.
- **Frame mode:** one full-frame request, with candidates matched to the verifier's boxes by IoU.
- **Fail-open:** if the verifier is missing, not ready, busy, past the deadline or answers with an
  error, the candidates are returned unverified.
- **Ordering:** verified replies may overtake other replies of the same model.
- **Metrics:** `verify_total{outcome}`, and `detections_suppressed_total{reason="verify"}`.

What the two modes trade (measured on Apple M1, `openvino:cpu`):

- **Crop mode at the defaults:** removes almost every night person false positive, but loses about a
  third of person recall; each crop costs a full verifier inference (about 70 ms there).
- **`mode: "frame"`, `min_confidence: 0.3`:** about as effective as the filters on false positives,
  with the same or better recall, and one extra inference per night frame with candidates. Start
  here.

All of the verifier's fields (`labels`, `iou`, `night_only`, `pad`, `max_crops`, `aliases`) are in
the `verify` row of [the config reference](../reference/config.md#the-config-file).

## Night model candidates

Five exportable models can serve as a `night_model`. Nothing is exported automatically: get one from
the Config page's *Resources* card, or with `fetch --resource model:<name>`, which only puts the files into the
models folder: press *Add to config* in the model's row on that card, or add it to `models` in the config file, then
[restart the service](install.md#controlling-the-service).

| Model | Source | License | Classes | Input |
|---|---|---|---|---|
| `mdv6-rtdetr-c` | MegaDetector v6 Apache RT-DETR compact (Microsoft), `MDV6-apa-rtdetr-c.pth`, Zenodo record 15398270 | Apache-2.0 | animal, person, vehicle | 640 |
| `mdv6-yolov9-c` | MegaDetector v6 Ultralytics YOLOv9 compact, `MDV6-yolov9-c.pt`, same record | AGPL-3.0 | animal, person, vehicle | 640 |
| `mdv6-yolov10-c` | MegaDetector v6 Ultralytics YOLOv10 compact (NMS-free), `MDV6-yolov10-c.pt`, same record | AGPL-3.0 | animal, person, vehicle | 640 |
| `exdark-rfdetr-small` | RF-DETR small fine-tuned on ExDark (DetectionBench), `dronefreak/exdark-rfdetr-small` | Non-commercial / personal use (ExDark) | 12 ExDark classes | 512 |
| `exdark-rfdetr-nano` | RF-DETR nano fine-tuned on ExDark (DetectionBench), `dronefreak/exdark-rfdetr-nano` | Non-commercial / personal use (ExDark) | 12 ExDark classes | 384 |

Which to pick (measured; details in [Measured](#measured)):

- **MegaDetector** (`mdv6-*`) is the IR animal and vehicle model: it suits `night_model` on IR
  cameras that watch for animals, not as a person verifier on streets. `mdv6-yolov10-c` is the
  cheapest.
- **The ExDark RF-DETRs** are non-commercial, so they are a benchmark reference rather than a
  recommendation.

MegaDetector reports `animal`, `person` and `vehicle`, not COCO labels such as `car` or `dog`; the
ExDark models report COCO spellings (no truck).

The ExDark RF-DETRs run in f32: OpenVINO's f16 (the CPU default on ARM) costs them most of their
confidence, so they are in `F32_MODELS`.

## Benchmark sets

| Set | What it is | Default |
|---|---|---|
| `exdark-night` | 160 low-light colour photos (ExDark), 458 persons | yes |
| `exdark-ir` | The same 160 photos converted to grayscale. An approximation of NIR, not real IR. | opt-in |
| `nir-night` | 204 real night IR frames from fixed camera traps (LILA BC, CDLA-Permissive): dog, cat, raccoon, car, other wildlife, and 80 hand-reviewed empty frames of vegetation, rocks and IR glare. Only 2 person boxes, because LILA removes most human images, so person is effectively scored as false positives only. | opt-in |

### Comparing variants

```
blue-onyx-prism benchmark --dataset nir-night --dataset exdark-ir --dataset exdark-night \
  --variants none,filters,pre:clahe,pre:gamma:0.6,night-pre:grayscale
```

`filters` uses the model's configured night rules. If none are configured, it uses the
`night-default` preset:

- night threshold 0.5;
- night person threshold 0.6;
- person aspect between 0.2 and 0.9;
- drop a person box that overlaps a potted plant.

### Benchmarking a model as served

To measure a model as it serves at night, with its own settings rather than trial variants, run it
**as served** (off by default; `benchmark.served`, the Benchmark page's *As served* checkbox):

```
blue-onyx-prism benchmark --dataset nir-night --dataset exdark-night --served
```

- Each night / IR frame goes through what the service does with it: the model's
  `night_preprocess`, its `night_threshold` instead of the day threshold, its night rules, and its
  verifier.
- With a `night_model`, the frame is answered by the night model (its own enhancement, threshold,
  filters and verifier, compiled on the same device). When that model is missing, disabled or fails
  to load, the frame runs on the model itself and the result says why.
- Day frames sweep the threshold as usual. Night / IR frames with a `night_threshold`, and those
  the night model answers, keep their threshold across the sweep, so the curves show what changing
  the day threshold does to the whole stream.
- The results are `<model>+served`, beside the bare model's, and are marked stale (`stale_rules`)
  when any of these settings change.
- `--served` does not combine with `--variants`.

Benchmark your own night snapshots with `--dataset dir:<path>`.

## Measured

On Apple M1 (`openvino:cpu`, threshold 0.5, 2026-10), the night filters cut person false positives
2–4x on IPcam-general, yolo26s and rt-detrv2-s for a small recall cost (IPcam-general 0.50 to 0.43);
on ExDark, CLAHE and gamma on every frame lowered person AP and recall; MegaDetector found 89–94% of animals on real IR. Tables,
caveats and method: [Night / IR measurements (2026-10)](../research/night-ir-2026-10.md).

## Related

- [Benchmark](benchmark.md): running and comparing benchmarks
- [Models](models.md): adding and exporting models
- [Configuration reference](../reference/config.md)
- [Prometheus metrics](../reference/metrics.md)
