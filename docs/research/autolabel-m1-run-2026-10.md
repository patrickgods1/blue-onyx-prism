# Auto-label on an M1 (2026-10)

How long the auto-labelers took on imported frames on an Apple M1 (MPS), from the first run with downloads to
a re-label with a trained model. The feature is in [the auto-label guide](../training/autolabel.md); a run
keeps its own per-frame times in `labeler_ms`
([Per-frame times of a run](../training/autolabel.md#per-frame-times-of-a-run)).

- **Date**: 2026-10. The commit that added the M1 run is dated 2026-10-22.
- **Hardware**: an Apple M1, PyTorch on MPS; the re-label ran on ONNX Runtime CoreML in a debug build.
- **Version**: not recorded.

## M1 run (MPS)

| Run | Time | Result |
|---|---|---|
| 16 imported MEVA frames, all four labelers, first run | 10 min 17 s, of it the downloads (MM-Grounding-DINO tiny 0.7 GB, RF-DETR L 0.14 GB, Qwen3-VL 2B 4.3 GB) | 34 boxes, all `review`: small, far people and vehicles at night (RF-DETR found people at 0.31-0.37, MM-Grounding-DINO alone vehicles at 0.2-0.4; Qwen3-VL answered "nothing" on the tiny crops) |
| 10 imported LILA night frames, all four labelers, weights in place | 54 s (about 20 s environment check and model loading) | 17 boxes: a dog both labelers found (fused 0.75, SigLIP dog 0.99) and a cat both found (0.72) were `review` only for being animals at night; a single-labeler "dog" SigLIP ranks as an opossum (0.86); a "truck" Qwen3-VL calls a rock |
| re-label of the same 10 frames with a trained yolo26n (person, car, dog) | 6.7 s (ONNX Runtime CoreML, debug build) | the reviewed frame whose dog the model missed went back to review first: "re-label by ...: 1 missed" |

Per frame on the M1 (from the script's `ms` per frame):

| Labeler | Per frame |
|---|---|
| MM-Grounding-DINO tiny | 1.3-2.8 s |
| RF-DETR L | 0.17-0.8 s |
| Qwen3-VL 2B | 1-3 s per frame with checked crops |
| SigLIP 2 | about 1.8 s for the first frame with animals (the text prompts are computed once) |

## Related

- [Auto-label](../training/autolabel.md): the labelers, their tiers and how to run them
- [Auto-label measurements (2026-11)](autolabel-2026-11.md): labeler cost per frame on an M1, proposal quality
- [Footage import measurements (2026-10)](footage-import-2026-10.md): the import runs that brought in these
  frames
