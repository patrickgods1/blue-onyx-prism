# Auto-label measurements (2026-11)

What the auto-labelers' proposals were worth against known boxes, what each labeler costs per frame,
what spot memory hid on one fixed camera, how reruns behaved on reviewed frames, and how the overlap
suggestions did in a blind test. The features these numbers shaped are in
[the auto-label guide](../training/autolabel.md).

- **Date**: 2026-11. The source text gives no dates; the commits that added these measurements are
  dated 2026-11-04 (overlap suggestions) to 2026-11-19 (the finisher thread).
- **Hardware**: named per study below (an Apple M1 on MPS, a machine with an NVIDIA GTX 1070 Ti).
- **Version**: the source gives no app version. MM-Grounding-DINO was loaded with transformers 5.17
  (see the guide's [Labelers](../training/autolabel.md#labelers)).

## Labelers' proposals against known boxes

**Method.** `scripts/research/eval_autolabel.py` scores the labelers' proposals against known boxes
(it changes no label file; the guide's
[Measuring auto-label](../training/autolabel.md#measuring-auto-label) says when to use it).

- Labelers: MM-Grounding-DINO tiny + RF-DETR L + Qwen3-VL 2B, the default 14 classes.
- A proposal is real when it has the label of a known box at IoU >= 0.5.
- *Public* is 588 frames of `coco-cctv`, `bmd45-cctv`, `exdark-night` and `nir-night`.
- *One camera* is 188 reviewed frames of a fixed overhead camera, nearly all people, so a figure there
  says nothing about vehicles or animals.

| Proposals | Public: per frame, real | One camera: per frame, real |
|---|---|---|
| All | 7.24, 39% | 7.20, 13% |
| Score >= 0.25, VLM yes | 2.74, 77% | 0.92, 96% |
| The rest at score >= 0.15 | 2.59, 24% | 2.35, 1.8% |
| Score < 0.15 | 1.91, 5.3% | 3.93, 0% |

What it shows:

- **A VLM no ranks a box; it does not disprove one.** On public sets 40% of the boxes at score >= 0.25 it
  said no to were real. Small, distant and dark objects are where it fails.
- **One camera does not generalize.** Score >= 0.25 with a VLM yes hid 3% of the real objects on the fixed
  camera, 25% on the public sets and 45% of the people on `exdark-night`.
- **Score < 0.15** holds 3.6% of the real objects the labelers found on public sets, per class: `truck` 10.7%,
  `cat` 5.1%, `bicycle` 5.0%, `motorcycle` 4.9%, `person` 3.1%, `car` 2.9%, `bird` 2.4%, `dog` 0%.
- **The question matters.** The earlier "What is in this image: a person, a vehicle, ..., a plant, or
  nothing?" called 75 of 171 real people `plant` (the same at batch size 1). "Is there a real person in this
  image? Answer yes or no." said yes to 169 of 173 real objects and 50 of 1,352 false boxes on the same crops.

These figures set the tiers in the guide's
[Likely, unlikely and hidden boxes](../training/autolabel.md#likely-unlikely-and-hidden-boxes)
(constants in `training/autolabel/triage.rs`).

## Labeler cost per frame (Apple M1, MPS)

**Method.** Median per frame on an M1 (MPS), one box per VLM call.

| Labeler | Per frame |
|---|---|
| Qwen3-VL check | 7.6 s (about 1 s per box, ~8 boxes) |
| MM-Grounding-DINO | 1.9 s |
| RF-DETR | 0.2 s |
| SigLIP | 0.07 s |

89% of the checked boxes had a fused score below 0.2. Boxes below the VLM check's minimum score
(`--vlm-min-score`, default 0.15) skip the check and are triaged without a VLM answer.

## Finishing a frame on another thread (GTX 1070 Ti)

**Method.** MM-Grounding-DINO tiny + RF-DETR L + SigLIP on its CPU path, no VLM, 220 day and IR frames,
2,259 proposals, on the GTX 1070 Ti machine.

| Finisher | Per frame |
|---|---|
| On the main thread (two runs) | 0.72 s |
| On another thread | 0.61 s |

Every proposal, score, source and species score was identical to both runs before.

## SAM 3 cost (GTX 1070 Ti)

About 5 s per frame on a GTX 1070 Ti with 22 prompt phrases (about 2 s plus 0.2 s per phrase), against
0.55 s for MM-Grounding-DINO tiny. It was not measured on Apple GPUs. Preview's rough time uses these
figures.

## Spot memory on one fixed camera

**Method.** One fixed camera; a time-split test: spots learned from the first 53 frames, applied to the
later ones.

- 87% of the false boxes sat in 33 fixed spots.
- Spots learned from the first 53 frames hid 657 of the 1,008 later false boxes and 0 of the 111 real
  ones.
- Real parked objects there were also being rejected frame after frame.

One camera is all the evidence so far, so treat these numbers as a first result.

## Reruns on reviewed frames

In a real run with both checks (Qwen3-VL, SigLIP 2) off, 22 of 41 reviewed frames reopened, mostly on
false boxes; with them on, 0 of 16. This is why a rerun reopens a reviewed frame only for a confident,
checked new object (the guide's [Rerunning labeling on part of the
dataset](../training/autolabel.md#rerunning-labeling-on-part-of-the-dataset)).

## Overlap suggestions: blind test and speed

**Method.** Judged pairs of the overlap check (RF-DETR L on a crop of the pair's union at score 0.1,
matched at IoU >= 0.6 and score >= 0.5): the 99 + 45 judged pairs at this point. Overlap frames
measured: 1,169, of which 382 were reviewed.

**What was measured** (the 99 + 45 judged pairs):

- **Drops**: the right box on 86 of 99 drops; 13 removed a real object. By the best other detection on
  the dropped box:

  | Best other detection on the dropped box | Failed drops |
  |---|---|
  | None | 2 of 31 |
  | Under 0.2 | 3 of 35 |
  | Under 0.3 | 2 of 17 |
  | 0.3 or more | 6 of 17 (the page warns about these) |

- **Two-object suggestions** were right on 36 of 45.
- **Drops from the witnesses alone** were not judged; on 197 settled pairs they went 187 right, 10
  wrong, a set that cannot show a real second object removed.

Because an automatic rule removed a real object 13 of 99 times, overlap suggestions are assist-only.

**Speed** (GTX 1070 Ti): 79 ms per crop, about 5 minutes for 3,578 crops. Cutting the crops on the
reader thread beside the decode, with the output flushed once per frame, gave on 528 crops of 186
frames the same bytes and no difference beyond run-to-run noise: 72 and 84 ms per crop before, 75 ms
after (RF-DETR L's load not counted).

## Related

- [Auto-label](../training/autolabel.md): the guide these numbers shaped
- [Night / IR measurements (2026-10)](night-ir-2026-10.md): why the night copy is added, never used in
  place of the frame
