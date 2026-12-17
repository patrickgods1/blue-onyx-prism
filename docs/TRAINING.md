# Training custom models

This page moved. Training on your own cameras is now described one step per page in
[docs/training/](training/README.md); the measurements are in [docs/research/](README.md#measurements).
Each heading below is kept so that old links land here, with a link to where its section is now.

## Can this machine train?

Moved to [Can this machine train?](training/README.md#can-this-machine-train).

## Families

Moved to [Families](training/train.md#families).

### Class head initialization

Moved to [Class head initialization](training/train.md#class-head-initialization).

### Apple MPS smoke runs (M1, macOS, PyTorch 2.14.0, 1 epoch)

Moved to
[Apple MPS smoke runs (M1, macOS, PyTorch 2.14.0, 1 epoch)](research/training-m1-2026-10.md#apple-mps-smoke-runs-m1-macos-pytorch-2140-1-epoch).

## The training environment

Moved to [The training environment](training/train.md#the-training-environment).

## Dataset

Moved to [Dataset](training/export.md#dataset).

### Labelling rules

Moved to [Labelling rules](training/export.md#labelling-rules).

### Input: review exports

Moved to [Input: review exports](training/export.md#input-review-exports).

### Assembly (`src/training/dataset.rs`)

Moved to [Assembly](training/export.md#assembly).

### Pre-flight report

Moved to [Pre-flight report](training/export.md#pre-flight-report).

### Ignore regions

Moved to [Ignore regions](training/export.md#ignore-regions).

### Class inventory

Moved to [Class inventory](training/export.md#class-inventory).

### Public night subset (`train-data:lila-night`)

Moved to [Public night subset](training/export.md#public-night-subset).

### Augmentation

Moved to [Augmentation](training/export.md#augmentation).

## Starting points and convergence

Moved to [Starting points and convergence](training/train.md#starting-points-and-convergence).

### Learning rate settings

Moved to [Learning rate settings](training/train.md#learning-rate-settings).

### Select best by

Moved to [Select best by](training/train.md#select-best-by).

## A run

Moved to [A run](training/train.md#a-run).

### Retry export

Moved to [Retry export](training/train.md#retry-export).

### System load during training

Moved to [System load during training](training/train.md#system-load-during-training).

### Metrics per epoch

Moved to [Metrics per epoch](training/trained-models.md#metrics-per-epoch).

## Comparing day, night/IR and mixed models

Moved to
[Comparing day, night/IR and mixed models](training/trained-models.md#comparing-day-nightir-and-mixed-models).

## Estimates

Moved to [Estimates](training/train.md#estimates).

### Speed and memory on an M1 (measured)

Moved to
[Speed and memory on an M1 (measured)](research/training-m1-2026-10.md#speed-and-memory-on-an-m1-measured).

## Footage import

Moved to [Footage import](training/import.md).

### Sources

Moved to [Sources](training/import.md#sources).

### Preview and the candidate budget

Moved to [Preview and the candidate budget](training/import.md#preview-and-the-candidate-budget).

### Parallel extraction and hardware decoding

Moved to
[Parallel extraction and hardware decoding](training/import.md#parallel-extraction-and-hardware-decoding).

### Disk space

Moved to [Disk space](training/import.md#disk-space).

### Frame selection

Moved to [Frame selection](training/import.md#frame-selection).

### Auto-label after import

Moved to [Auto-label after import](training/import.md#auto-label-after-import).

### M1 run (debug build, MPS)

Moved to
[Sample imports on an M1 (debug build, MPS)](research/footage-import-2026-10.md#sample-imports-on-an-m1-debug-build-mps).

## Auto-label

Moved to [Auto-label](training/autolabel.md).

### Measuring auto-label

Moved to [Measuring auto-label](training/autolabel.md#measuring-auto-label).

### Likely, unlikely and hidden boxes

Moved to [Likely, unlikely and hidden boxes](training/autolabel.md#likely-unlikely-and-hidden-boxes).

### Spot memory of fixed cameras

Moved to [Spot memory of fixed cameras](training/autolabel.md#spot-memory-of-fixed-cameras).

### Choosing classes

Moved to [Choosing classes](training/autolabel.md#choosing-classes).

### Labelers

Moved to [Labelers](training/autolabel.md#labelers).

### SAM 3 as the open-vocabulary labeler

Moved to [SAM 3 as the open-vocabulary labeler](training/autolabel.md#sam-3-as-the-open-vocabulary-labeler).

### Night and IR frames

Moved to [Night and IR frames](training/autolabel.md#night-and-ir-frames).

### Rerunning labeling on part of the dataset

Moved to
[Rerunning labeling on part of the dataset](training/autolabel.md#rerunning-labeling-on-part-of-the-dataset).

### Label with any model

Moved to [Label with any model](training/autolabel.md#label-with-any-model).

### Self-training

Moved to [Self-training](training/autolabel.md#self-training).

### Find missing labels

Moved to [Find missing labels](training/autolabel.md#find-missing-labels).

### Overlap suggestions

Moved to [Overlap suggestions](training/autolabel.md#overlap-suggestions).

### Dataset check (cross-check)

Moved to [Dataset check (cross-check)](training/dataset-check.md).

#### Static spots

Moved to [Static spots](training/dataset-check.md#static-spots).

#### Closer look at loose labels (`tighten`)

Moved to
[Closer look at loose labels (`tighten`)](training/dataset-check.md#closer-look-at-loose-labels-tighten).

#### Quick check with a model

Moved to [Quick check with a model](training/dataset-check.md#quick-check-with-a-model).

### Refine tab

Moved to [Refine tab](training/dataset-check.md#refine-tab).

### M1 run (MPS)

Moved to [M1 run (MPS)](research/autolabel-m1-run-2026-10.md#m1-run-mps).

## Train area

Moved to [Train area](training/README.md#train-area).

### Counts

Moved to [Counts](training/README.md#counts).

### Forms

Moved to [Forms](training/README.md#forms).

### Text on the tabs

Moved to [Text on the tabs](training/README.md#text-on-the-tabs).

### Next step

Moved to [Next step](training/README.md#next-step).

### Jobs tab

Moved to [Jobs tab](training/README.md#jobs-tab).

### Review pace in boxes

Moved to [Review pace in boxes](training/README.md#review-pace-in-boxes).

## Command line

Moved to [Training commands](reference/cli.md#training-commands).

## Still to verify on an NVIDIA machine

Moved to [Still to verify on an NVIDIA machine](training/train.md#still-to-verify-on-an-nvidia-machine).
