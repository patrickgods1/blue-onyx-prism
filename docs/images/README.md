# Images

Screenshots of the web UI and the README's charts. The rules for adding images are in
[Writing the docs](../WRITING_DOCS.md#layout-rules).

## Screenshots

`screenshots/<page>-light.png` and `<page>-dark.png`, taken 2026-12-17 on an Apple M1 from a release build of
commit `133f7e4` (version 0.3.0 before its release; its code differs from `main` at `24fb419` only in help
texts, comments and packaging paths): `review`, `home`, `test`, `compare` and `tune` (Benchmark), `trained`
(Trained models, with a run's training charts) and `models` (Config, Models card).

- **Data shown**: public data only. The frames are the pinned MEVA sample
  (`train import --dataset meva-sample`): MEVA (Multiview Extended Video with Activities), Kitware Inc. and
  IARPA DIVA, [mevadata.org](https://mevadata.org), licensed
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The screenshots show them changed: frames picked
  from the clips, scaled, and with detection and label boxes drawn over them. The benchmark results are the
  run in [Speed and accuracy on an Apple M1](../research/performance-m1-2026-12.md), on the public sets
  `coco-cctv` and `exdark-night`. The models are catalog models, plus one YOLO26n trained for a few minutes on
  the demo frames.
- **The install**: a fresh data folder holding only that data, the default ports, one account. The
  auto-label's boxes on the demo frames were accepted or rejected in bulk by the auto-label's own verdicts,
  unchecked, so that the training run had labels; the trained model is not a usable model.
- **Capture**: Chrome at 1440 x 900 and device scale 2, light and dark colour schemes, then scaled to 1440 px
  wide and reduced to a 256-colour PNG (each under 400 KB); the Test shots are cut above
the page footer. Before an image is added, its page text is
  searched for paths, host names and private model names, and the image is looked at.

## Charts

`charts/<id>-light.svg` and `<id>-dark.svg`, generated from `charts/data.json` by
`python3 -I scripts/docs/gen_readme_charts.py` (CI runs it with `--check`). Each chart names its source page,
device, image set, version and date in the data; its full table is on that source page.
