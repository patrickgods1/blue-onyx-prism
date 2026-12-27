# Review labels

How to review the frames the collector saved or an import brought in, on the Train area's **Review** tab: what
a frame starts with, how saving decides each box, the queue and the orders it serves frames in, the bulk
tools, unwanted classes, duplicates, parked spots and every key. For anyone labelling frames for training or
for the *Your cameras* benchmark. The label file's format is in [Dataset file
formats](../reference/file-formats.md#label-file-version-1); exporting the reviewed frames is
[Export](export.md#export).

## Quick path

1. Open **Review** (`/train/review`). It works on the dataset folder, or on another folder you choose ([Folder
   under review](#folder-under-review)).
2. Take the frames in the default order, *Recommended*, which serves the frames that teach a model most first
   ([Queue](#queue)).
3. On each frame, accept (`a`) or reject (`d`) each box, draw what is missing, then save (`s`) ([Deciding a
   frame](#deciding-a-frame), [Keyboard](#keyboard)).
4. Let the bulk tools save the frames the auto-labelers already settled ([Saving, revisions and bulk
   accept](#saving-revisions-and-bulk-accept)).
5. Hide the classes you do not review ([Unwanted classes](#unwanted-classes)).
6. Mark the cars that stay put with *Real, parked* ([Spots](#spots)).
7. Export the reviewed frames for training ([Export](export.md#export)).

## The Review tab

The **Review** tab (`/train/review`, admin only like the rest of the Train area) shows one frame at a time
with its boxes. Each decision is saved in `<stem>.labels.json` beside the sidecar. The sidecar is never
changed.

### Folder under review

The page works on the dataset folder, or on another folder in the same layout (an import saved with
*Save frames to* / `train import --out-dir`).

1. Open *Folder under review* (a native folder picker; the route is `POST /v1/review/folder` with `{dir}`).
2. Pick the folder. It is saved as `collect.review_dir`. An empty `dir` goes back to the dataset folder.

The queue, the label saves, the exports, the X-AnyLabeling import and auto-label runs then use that folder.
The collector and the Collect tab keep `collect.dir`.

When its drive is not connected, the page and every action say that the folder is not available and name it (503
`folder_missing`); nothing is counted, changed or created. A dataset folder nothing was collected into yet is
empty, not missing ([Disk](collect.md#disk)).

### Rescan folder

*Rescan folder* (beside *Review this folder*, `POST /v1/review/rescan`) reads the folder under review again
now. Use it after a change made outside the app:

- a label file or sidecar edited in place, which a folder of 2,000 frames or more otherwise shows only after
  its 30-minute walk of everything;
- frames another process added;
- a day folder copied in.

What a rescan does:

1. The review index walks every frame while the rows it has keep serving. The page shows "Indexing x of y"
   until that walk is in.
2. The reviewer's history, the parked-spot table of the Recommended order and the Train strip's and Refine
   tab's counts are dropped and counted again.
3. The frame on screen is opened again, unless it has unsaved edits (a later save of a file changed on disk is
   a conflict, as always).
4. It lists the **strays** and the unlisted frames (below).

A rescan never writes, moves or deletes anything in the folder, unless you ask it to repair the index (below).

**Strays.** Images in the folder that no frame of the layout names, so neither the queue nor an export can see
them:

- a `.jpg` in a day folder with no `index.jsonl` or `review-queue.jsonl` line;
- another image type (`.png`, `.jpeg`, `.bmp`) there;
- any image directly in the folder, a scene folder or a camera folder.

Other subfolders (an export's `images/`, `refine/`, `spots/`) are not looked in, symlinks are not followed,
and a folder that cannot be listed is counted as unreadable. So is an `index.jsonl` or the `review-queue.jsonl`
that cannot be read: the `.jpg` files whose line may be in it are then not called strays or unlisted. The answer
names up to five strays (sorted), the page the count and the first. **Import** is how outside images enter the layout; it
never reads the frame folders of the folder under review, so copy the strays to a folder outside it first.

**Unlisted frames.** A `<stem>.jpg` with its `<stem>.json` sidecar beside it and no line is not a stray but an
**unlisted frame**: the collector wrote it whole, and a copy or restore of the folder left its index line
behind (the `index.jsonl` was taken before the frame came, or not copied at all). The rescan counts these
apart (`unlisted`, with the first five), and Import would add them twice. To add their lines:

- *Add the index lines* on the message (`POST /v1/review/rescan` with `{"repair_index": true}`), or
- `blue-onyx-prism repair-index [--dir <folder>] [--dry-run]` (the Review folder of the config by default;
  safe while the service runs).

Either writes each missing line from the sidecar: the one `IndexLine` the collector would have written, with
`scene` and `camera` those of the day folder and `bytes` the image's and the sidecar's size.

- Only lines are added: no image, sidecar or label file changes, and a line already there is never touched.
- Each day folder is done under the dataset's index lock, so the collector, an import and retention never lose
  a line to it.
- A frame whose sidecar does not parse, or names another frame, gets no line and is listed with the reason. A
  day folder whose index cannot be read is left as it is, and while the review queue cannot be read no line is
  added at all; both count as failed, and so does a folder that cannot be listed.
- Run it again after a copy that was running; a frame with a line is skipped.
- A frame whose line has a damaged byte gets a good line too; the damaged one stays. When the line may be a newer
  version's, the frame stays unlisted and the log names it; the newer version lists it.

## Deciding a frame

### What a frame starts with (pre-fill)

A frame without a label file starts with every sidecar box of a wanted class as `pending`, in this order:
`predictions`, `suppressed`, `below_threshold`, `verify.found`.

- Labels are mapped onto the list's spelling (exact, ignoring case, then the COCO / VOC aliases: a VOC-spelled
  model's `pottedplant` is `potted plant` when that is listed, with `model_label: "pottedplant"`).
- A box of no listed class, or of a hidden class ([Unwanted classes](#unwanted-classes)), is left out. The
  sidecar keeps it.
- A box is left out if an earlier box has the same (mapped) label and IoU >= 0.95 (for `verify.found`, IoU >=
  0.5).

Label files written before this rule can still hold model boxes of other classes:
*Reject boxes of unwanted classes* clears them ([Unwanted classes](#unwanted-classes)).

### The save rule

When a frame is saved as `reviewed`, each `pending` box becomes:

| Box | Becomes |
|---|---|
| A prediction | `accepted` |
| An `auto` box | `accepted` |
| A `human` box | `added` |
| A suppressed, below-threshold or verifier-found box the auto-labelers confirmed (`triage: accept`, no `auto_label`) | `accepted` |
| Any other suppressed, below-threshold or verifier-found box | `rejected` |

In short, the reply's boxes are kept unless you reject them. A box the reply did not report must be restored
explicitly, or confirmed by the auto-labelers. Restoring a wrongly suppressed person is false-negative
evidence for that rule. The page applies the same rule before you save.

Every accepted or added label must be in `collect.classes`. A box with any other label must be relabeled or
rejected before the frame can be saved as reviewed.

### Working on the frame

- **Select** a box by clicking it. **Draw** a new one by dragging on the image.
- **Resize** the selected box by dragging any edge or corner, or **move** it by dragging inside it. Touch
  screens show handles at the corners and sides instead; a small box gets corners only, and a very small one
  none, so a drag moves it. A moved or resized box is accepted. Any key pressed during the drag ends it where
  the box is by then (undo takes it back to its start), except the save key (below), Space and `h`.
- **Deciding a box moves to the next one**: the next likely (★) box, then the next flagged (`?`) one, then the
  next pending one, then each accepted or rejected box not checked yet (the check pass, marked *to check*).
- **Zoom.** The frame is a zoomable editor. The wheel always zooms over it, up to 16x, with sharp pixels at
  high zoom; the *+* and *-* buttons and the View menu zoom too. The last choice of *Fit whole frame* or
  *Zoom to box* is remembered for the next box and frame; after a zoom you set yourself (wheel, pinch, pan,
  overview drag) the next box is framed with *Zoom to box*.
- **Box lines** are 1 px, drawn just outside the box's edge so the object's own edge stays visible. A decided
  and checked box shows only its number; the pointer over a box, or selecting it on a touch screen, shows its
  full tag.

The colours are in the legend under the frame (on two lines where one is too narrow):

| Legend | Meaning |
|---|---|
| proposed | pending, accepted on save |
| likely ★ and flagged ? | outlined; a decision before saving; flagged boxes after a run that sorted them are drawn quieter |
| accepted | accepted |
| drawn | drawn by you |
| rejected | dashed; a pending box under the threshold or suppressed is dashed too and rejected on save unless accepted |
| hidden | dashed, dimmed |
| a dataset check's proposed box | dashed violet; not a box until accepted; a box it asks about is outlined in violet |

### While a save is on its way

**Save & next** and **Skip** (it saves the frame as skipped) pause the page until the next frame is on screen:
nothing edits a box, moves on or saves again, so no edit is lost with the frame you leave or lands on the next
one. When that takes more than a second the frame dims and the page says *Saving…*, then *Saved. Loading the
next frame…*. The page still scrolls with the wheel (over the frame it zooms), a finger, Page Up, Page Down,
Home and End, but not with the arrow keys or Space. The View sliders and links work too. A drag that is still
running when you press the save key stops where it began. A key you still hold when the next frame comes does
nothing until you press it again, except Space (pan) and `h` (hide the boxes), which go on working, unless the
focus is on a control that takes the key itself (a list, slider or text field; for Space also a button or a
checkbox).

| What happens | What the page does |
|---|---|
| The save is refused | The frame and your edits stay on screen, with the reason. When the frame changed since you opened it, **Reload frame** shows what is stored and drops your edits. A filter you changed just before applies from the next frame. |
| No answer within 20 s (counted again after you sign in) | The page is free again and your edits are kept. The save may or may not have arrived: press the same button again. If that is refused, the earlier save may be your own: **Reload frame** shows it. |
| Saved, but the next frame is not there within the same 20 s | The page says the frame is saved. **Next** tries again. |
| You reload the page during a save | The frame opens with your edits if the save had not arrived, else as it was saved. Edits made after a save that got no answer are dropped when that save arrived after all; the page says so. |

### What is around the frame

- **Progress row.** On a wide screen a progress row sits over the frame: the frame's place in the queue
  (`15 / 250`, or `249 left` for an order worked out again after every save), the box meter (`3 / 8 done`) and
  what is left to decide, then the frame's camera, scene, time, random pick, the session's pace and *Details*.
  When the editor is narrow the facts make way (pace first, then time, scene and camera; all of them stay in
  *Details*); the progress always shows. The view buttons sit under the frame.
- **Overview.** An overview of the whole frame, with the zoomed part outlined, sits at the top of the side
  panel (the default) or, with `o`, *Overview in a corner* (View menu or Panel options) always shown in a
  corner of the frame. Under 900 px wide `o` (or View's *Show the overview*) shows or hides it over the frame
  instead; it starts hidden, so the frame takes the width. Drag the outline to pan, use the wheel over the
  overview to zoom, tap an empty spot to centre the view there, or tap a box to select it.
- **Side panel width.** Drag the side panel's left edge to set its width (arrow keys on it too); it is kept
  for your next visits and never takes more than 60% of the page. Until you set one (and after a double-click
  on the edge) the panel takes the width that lets the frame fill the window's height, 280 to 400 px, but
  never narrower than its buttons and the box's question need whole.
- **Fitting the window.** The work area fits the window under the title, the counts and the filters, so the
  page does not scroll when it loads. Only when they leave it too little room (an open Filters card, a short
  window, a phone on its side) does each new frame scroll the page to it.
- **Narrow screens and phones.** Under 900 px wide the frame box takes the shape of the tallest frame seen (a
  16:9 camera gets no black band; a first 4:3 frame makes it taller once). A phone on its side keeps the frame
  and its view buttons over the bars at the foot, which are fixed to the window's foot there (the six answers
  in one row, and the row of Back, Skip, Next and Undo over them); the legend, the message and the card are a
  scroll away. Under 900 px a message whose line is under the bars or off screen shows just above the bars
  until the next key or tap (a save's green note does not: the next frame is the news), and *Look in quarters*
  (`Shift+Q`) brings the frame back on screen first.
- **Messages.** What the card's note already says (*Anything missing?*, what saving does) is not repeated on
  the message line while the card is on screen.

### View menu and the image setting

The View menu opens upward on a wide screen; on a phone it is a sheet over the screen's foot, closed with
*Done*, so the frame stays in sight. It also holds the image setting, which changes only what you see, never
the frame:

- the mode (`v`): the tool row's *Enhance* button shows it (`Enhance: auto (off)`);
- *Brightness* (`[` / `]`): a gamma that lifts the shadows without clipping the highlights;
- *Contrast* (`{` / `}`): about the frame's median level, so a dark frame does not go black;
- *Reset image* (`Shift+0`).

The setting stays from frame to frame and for your next visits. *Label size* (8 to 24 px, 12 by default) sets
the size of the boxes' tags at every zoom; it is kept too, and *Reset image* leaves it.

## How later proposals merge

Later proposals (`source: auto` boxes, or a newer model's detections) are merged by `labels::merge_proposals`,
never by overwriting the file. Each proposal is compared with the existing box of highest IoU at or above 0.5
(any label):

| Match | Result |
|---|---|
| No box | The proposal is added as `pending`. |
| A box with the same label | The proposal is dropped. The existing decision wins: a rejected box stays rejected. |
| A box with another label that is decided (`accepted`, `added` or `rejected`) | The proposal is added as `pending`, as a disagreement. |
| A box with another label that is still `pending` | The proposal is dropped. |

The auto-labeler (`training::autolabel::triage::apply`) runs two steps before this rule, per proposal, against
the boxes the file had before:

1. The best box of the same label without auto evidence gets the proposal's evidence (the proposal is then
   dropped by the rule above).
2. When no box of the same label matches and the best box is a `pending` one of another label without auto
   evidence, that box gets the proposal's evidence as a class suggestion (`auto_label`, `auto_score`, triage
   `review`) and the proposal is dropped.

A `reviewed` or `skipped` file that gains a box goes back to `unreviewed` and keeps its other decisions. This
is how the self-training loop sends disagreements back to review.

A `--missing-only` run (`triage::apply_missing`) uses its own rule instead: a looser match against training
and pending boxes, and proposals may replace rejected boxes no reviewer judged. See *Find missing labels* in
[Auto-label](autolabel.md).

## Queue

What you do: open Filters to narrow the frames (scene, camera, **Class**, *Date*, auto-label state) and pick
an **Order**; then work frame by frame. **Next** skips a frame without saving; a save usually takes the frame
out of the list and opens the one after it. The counts above the frame follow every filter but `status` and
`auto`. Behind the page, `GET /v1/review/next` lists the frames; this section gives its rules, then
[How the queue orders frames](#how-the-queue-orders-frames).

### Filters

`GET /v1/review/next` lists the frames of `review-queue.jsonl`, or with `source=all` also every indexed frame.
It accepts these filters: `bucket`, `scene`, `camera`, `label`, `status` (default `unreviewed`; also
`reviewed`, `skipped`, `any`) and `auto`, and the orders `order` and `balance` (below).

| `auto=` | Frames |
|---|---|
| `review` | a pending box triaged `review` (auto boxes, annotated model boxes, class suggestions) |
| `accept` | the auto-labelers' triage alone settles the frame (below) |
| `nothing` | `auto_run` set and no box carries auto evidence (the labelers found nothing) |
| `none` | never auto-labelled: no `auto_run` and no auto evidence (frames without a label file too) |
| `repeats` | spot edits or parked spots settled every box (`repeat_spot`, nothing pending, no accepted box the VLM said no to) |
| `overlaps` | stacked or overlapping boxes no reviewer has looked at (no `overlaps_checked`), any review status |
| `both` | a pending box two or more labelers found (`labelers`), of a wanted class; most such boxes first (item field `agreed_boxes`) |
| `dismissed` | a dismissed box (`reason: "auto_dismissed"` or `"spot_dismissed"` from a labelers run, `"size_floor"` from the size floor rule), pending boxes or not. The page shows those boxes on these frames |
| `refine` | a live suggestion of the dataset check (the label file's `refine`; `refine::live` with the class list), any review status; never a skipped frame or one without a label file. Strongest first (item fields `refine_strength` and `refine_open`). `refine_kind=add\|tighten\|relabel\|verify` (only with `auto=refine`, else 400) counts that kind alone |

`auto=overlaps` obeys `status` and `source` like the other filters, and most frames with overlaps need
`status=any&source=all`: a reviewed frame is often not in `review-queue.jsonl`, and reviewed frames need this
cleaning too. Choosing *overlapping boxes* on the page sets both. The dataset check behind `auto=refine`:
[Dataset check](dataset-check.md).

A frame is **accept-ready** (`labels::auto_accept_eligible`) when all of these hold:

- it is `unreviewed`, not confirmed empty, and has no `disagreement`;
- it has at least one pending box triaged `accept` without a class suggestion;
- every other pending box is a suppressed, below-threshold or verifier-found model box without auto evidence
  (rejected on save).

A pending prediction the labelers did not confirm keeps the frame out, and so does a dismissed box: nobody has
seen it, and saving would call the frame complete.

**`label`** keeps the frames that have a box of that class.

- With a label file, these are its boxes that are not rejected (accepted, added and pending ones). Without
  one, they are the sidecar's `predictions`.
- The value must be a valid class name (1 to 64 characters, no control characters). It need not be in the
  class list, so a model label such as `class_7` works too.
- The answer's `labels` lists the classes of the frames the other filters keep, for the page's **Class** list
  (which also holds `collect.classes`). The auto-label form passes it on like the other filters.

### Date range and the two date orders

`date_from` / `date_to` (`YYYY-MM-DD`, inclusive, either optional, an empty value unbounded; a bad value is
400) with optional `time_from` / `time_to` (`HH:MM`, 24 h) keep the frames taken in the range.

- A time without its date, or From after To, is 400. From equal to To keeps that one minute.
- The range is on the frame's own time (the sidecar timestamp) in the configured `timezone`: From at
  `time_from` (00:00 if none), To through the end of `time_to`'s minute (the whole day if none).
- The day folder is not used: older collectors named day folders in UTC, so evening frames sat under the next
  day.
- Page: Filters > *Date* (presets Any date, Last 7 days, Last 30 days, Older than 30 days, counted back from
  today in the page's zone) with *From* / *To* day pickers, each with a time (enabled once its day is set).
- The answer's `dates` is `{first, last}`, the earliest and latest frame day (configured zone) among the
  frames the scene, camera and bucket filters keep (null for none); the pickers show it as their hint.
- Bulk actions (`accept-auto`, rejects, ...) and the auto-label link follow the range like every other filter;
  spots stay per camera over all time.
- Random picks are off under a range, since the pool is hashed over all frames and a range would skew it.

`order=newest` / `order=oldest` (*Newest first* / *Oldest first*) sort by the frame's time (the sidecar
timestamp, UTC), then by path, and override an Auto filter's own order. With `balance=` either is 400 (the
page never sends both).

### Moving through the queue

`after=<frame>` returns the frame after the one shown, which is how **Next** skips a frame without saving.
After the last frame it returns the first one again with `"wrapped": true`.

A save usually takes the frame shown out of the list, so `after` names a frame that is no longer listed.
`then=<frame>`, the frame that was next after it, is then the answer itself, at the saved frame's old position
(`queue::next_after`). A listed `after` wins over `then`, and with neither listed the answer is the first
frame. `then` alone gives the position of the frame on screen.

### Counts

The answer also carries the counts: reviewed, remaining, skipped, confirmed empty, rejected boxes, accepted
boxes per class, and the frames to review (`auto_review`) and accept-ready (`auto_accept`) by the `auto`
rules. The counts follow every filter except `status` and `auto`.

`audit_accepted` and `audit_rejected` count the audit boxes of reviewed frames a reviewer found real or not. A
bulk reject by score or class, a duplicate and a too-small reject are no verdict and count as neither, while
*Reject the rest* counts as not real. The page shows them as *Hidden-box check: 1 of 40 was real*, with a
percentage from 20 boxes on.

### How the queue orders frames

Which order applies:

| Request | Order |
|---|---|
| no `auto=`, no `balance=`, and `order=recommended`, empty or absent | [Recommended (default)](#recommended-default) |
| `order=uncertain` (*Most uncertain first*), or any `auto=` filter with `order` absent, `recommended` or `uncertain` | [Most uncertain first](#most-uncertain-first), with the `auto=` filters' own orders where they have one |
| `balance=` | [Balancing the dataset](#balancing-the-dataset) (with `order=newest` / `oldest`: 400) |
| `order=newest` / `order=oldest` | the frame's time ([Date range and the two date orders](#date-range-and-the-two-date-orders)), with an `auto=` filter too |
| any other `order` | 400 |

`order=uncertain` (*Most uncertain first*) is the order below. An `auto=` filter keeps its own order under
`order=recommended` or `uncertain`, and `order=newest` / `oldest` override it. `balance=` keeps its order
under `recommended` or `uncertain` and is refused (400) with `newest` / `oldest`; it weighs reviewed frames
per class, scene and camera (below). Only this route reads `order`
(`server::review::next_order`): bulk actions, previews, the auto-label `select`, the Coverage card and spots
keep the uncertainty order.

#### Recommended (default)

With no `auto=` and no `balance=`, `GET /v1/review/next` sorts by `collect/labels/recommend.rs` and
`collect/labels/need.rs` (`order=recommended`, or no `order`; page: Filters > **Order**, *Recommended*).

The goal: the frames reviewed next most raise each camera's recall on every class it sees, from varied
examples. Labelling neighbouring frames of one clip teaches a model little more than one of them; a parked car
on its hundredth frame teaches nothing; a raccoon the camera model called a cat, a person at night the camera
model scored below its threshold, or a class the trained model keeps missing on one camera teaches most. So:

1. a re-label disagreement first, repeat-only frames last (as below);
2. the **need** (item field `need.visit_score`, below), divided by the event rank, in bands of 100
   (`NEED_BAND`), highest first, so the most uncertain frames lead within a band;
3. the uncertainty order below, from more likely boxes on; then newest, then by path.

In the default view one slot in five is a [random pick](#random-picks) instead.

#### The event rank

Item field `event_rank`, 0 = the event's first frame to review; the page's details show *event: frame N*.

- **An event** is one camera's activity: frames of one day folder (`<scene>/<camera>/<date>`, so an event ends
  at midnight of the zone the folder was named in, and at a scene change) at most 60 s apart (`EVENT_GAP_S`),
  at most 600 s from its first frame (`EVENT_MAX_S`).
- **Frames that are an event of their own** (`recommend::own_event`): a frame whose time does not parse, and
  an imported frame without a real time within its source (sidecar `model: "import"` with no `provenance`,
  `provenance.kind: "image"` or no `provenance.time_offset_s`: image-folder imports carry file times, and
  import already spread its frames out).
- **Imported video frames.** A frame of an imported video (also a URL or dataset import) with an offset has a
  real time, the video's start plus the offset, and joins events like a collected frame.
- **Which frames count.** Events are built over the frames the counts count (every filter but `status` and
  `auto`), so they do not split as frames get reviewed. A frame's rank is the decided (reviewed or skipped)
  frames of its event the queue does not list, plus the listed frames of its event ahead of it by the need at
  rank 0.
- **The rank divides the need**: `need / (1 + rank · P)` (`need::visit_score`, integer math), P = 1, or 1/4
  when the **visit expands**: its event holds a decided training box of a class under the floor or of the
  camera's catch-up class (below), so a rare animal's visit serves more of its poses (item field
  `need.expanded`; the details say *frame N of a raccoon visit*).

#### The need

**The need** of a frame f (camera m, scene s, date folder d): per wanted class k of its candidate boxes b,

```text
κ_b  = (kept + 1)/(proposed + 1) of m's reviewed proposals of k for a weak box,
       (kept + 5)/(proposed + 5) for a strong one, 1 for a decided one
a_b  = e_b · (1/4 at a parked spot of m) · (2 if missed or a gap, e_b >= 0.5 and κ_b >= 0.5)
           · (1 + 10/(10 + n_{m,k,region(b)}))/2 · κ_b
one object: candidates of classes labelers confuse (an animal with an animal, a vehicle with a vehicle;
            never a person, never an animal with a vehicle), of areas within a factor 2, at IoU >= 0.5 or with
            80% of the smaller box inside the other, are one object, two decided boxes never; only its best
            class (a decided box's, else the largest Σ a_b · w_k) keeps its boxes
E_k  = crowd(S) = min(S, 1) + 0.5 · min(max(S − 1, 0), 2),  S = Σ a_b   (3 full boxes count 2, at most 2)
w_k  = v_k · D_k · F_k · r_k · U_k · g_k
v_k  = ½·100/(100 + n_{k,s}) + ½·30/(30 + n_{m,k,s})
D_k  = 1.5 if d is a new day of (m, k, s), else 1
F_k  = 3 while class k has fewer than 20 whole reviewed boxes (every camera and scene, parked ones too);
       when it is mostly false (proposed on 20 or more reviewed frames, every camera, and kept on fewer
       than a fifth), only on a frame with a strong or decided box of it that is its object's class: its
       lone weak boxes lose it
r_k  = 1 + 2·m̂   (m̂: the held-out miss rate of k on m in s, shrunk)
U_k  = 2 for camera m's lowest-recall class, else 1
g_k  = 2 on the split the cell needs: d is a held-out day and (m, k, s) has fewer than 20 held-out boxes,
       or d is a training day and (m, k, s) has 20 or more; else 1
V    = Σ_k E_k · w_k
H    = 0.5 · crowd(Σ_b f_b · 20/(20 + h_{m,k}) · v_k · region_b)
       f_b = max(1 − κ_b, 0.5 if the VLM said no) for a likely false box (κ_b < 0.5 or a VLM no), else 0
empty frame (no candidate): V = 0.3 · 100/(100 + empty_s) · (1 + 3 · p_{m,s}), H = 0
need = round(1000 · (V + H))
```

The terms:

- **Candidates** (`need::of_file`, `need::of_reply`), of the wanted classes only (`collect.classes` without
  `collect.hidden_classes`):
  - every box of an unreviewed or skipped frame that is not rejected and no ignore region, plus a second one
    for a box's class suggestion (`auto_label`, at `auto_score`: the merge keeps only the suggestion when the
    auto-labelers find a raccoon on a pending "cat");
  - a frame without a label file: the reply's predictions, plus the sidecar's `below_threshold` and
    `suppressed` boxes.
  - At most 8 pending candidates of a class are kept (the strongest).
  - One under 0.1 of evidence adds no need: it counts only when it is likely false (a VLM no, or κ under 0.5),
    for its hard-negative share alone, and a frame with nothing else is no empty frame: it scores its `H`
    (item field `hard_only`; the details:
    *likely false dog · ...: nothing else to label here; rejecting it teaches the model*).
  - A reviewed frame gives the tally its training boxes, its hard negatives and its judged proposals, and the
    parked spots its training boxes unless an export leaves it out (a pending box, a training label not in the
    class list).
- **Missed** (`need::missed`): a pending box with evidence the camera model did not alert on (an auto-labeler
  found it: `source: auto` or any `labelers`; or the camera model scored it below its threshold or a rule
  suppressed it), with no prediction of the same object (vehicle classes are one) at IoU >= 0.5 on it. A class
  suggestion is always missed. It doubles only a box of evidence 0.5 or more on a camera that keeps at least
  half of the class's proposals, so a labeler's false-positive pattern never gets the most; the item field
  `need.missed` names a doubled box.
- **Evidence** `e_b` (`need::evidence`): a decided box 1; a pending box **strong** (1) with two or more
  labelers, `agree`, `likely` or a VLM yes; else `sqrt(score) · 0.5`.
  - A VLM no multiplies either by 0.25 and makes the box weak (it ranks lower, never hides).
  - A VLM check counts by its `ok` here, in either format: an older run's category answer (`plant` where
    `animal` was expected) is a no too.
  - SigLIP's `species_scores` make no box strong: they sum to 1 over the wanted animals whatever the crop
    shows, so they name an animal without showing there is one.
- **κ** (the camera's kept share of the class's proposals) weighs every pending box, strong ones with a
  gentler prior (five kept proposals instead of one), so the order learns from each camera's rejects: thirty
  rejected strong proposals bring that camera's strong boxes of the class to a seventh, another camera's stay
  as they were. The item's `kept` / `proposed` show only when κ lowered a box of the class.
- **Hard negatives** (`H`, item fields `hard_negative` and `hard_class`): every frame also gets a value for
  its likely false boxes, as rejecting them teaches the model what the camera's false boxes look like, until
  the camera has about 20 hard negatives of the class (`h_{m,k}`: reviewed rejected machine boxes, not
  dismissals, duplicates or ignore regions). It is weighed by the class's diminishing returns and the box's
  region only, never by the floor, recall or catch-up gains, so a real object outranks a likely false one of
  its class at equal counts; likely false frames come up now and then (the details:
  *likely false person: rejecting it teaches the model*, or *some may be false* when they are of the frame's
  top class).
- **Reviewed boxes** `n` (`need::CellTally`, integer quarter-boxes, so the order frames are read in changes
  nothing):
  - a training box of a reviewed frame counts 1, a quarter at a known parked spot of its camera (`statics`,
    the Refine tab's Static objects);
  - counted per (class, scene) over every camera, per (camera, class, scene), per (camera, class, region: the
    box centre on a 3 x 3 grid of the frame), and the days per (camera, class, scene); the floor counts whole
    boxes;
  - they are the reviewed frames the view counts: with a `scene`, `camera`, `label`, `bucket` or `source`
    filter the need weighs within that view;
  - `empty_s`: reviewed frames of scene s with no wanted training box; `p_{m,s}`: the share of camera m's
    reviewed frames in s with an animal's box (an "empty" frame of a camera that sees animals may hold one
    nobody proposed);
  - the answer's `need` holds the per class and scene counts (page: *Counts*, *Reviewed boxes*).
- **Recall** (from `runs.json`: per scene the newest finished run measured on held-out frames,
  `collect/labels/recall.rs`): m̂ is the camera's miss rate of the class in the scene shrunk toward the
  class's, the scene's and the overall rate (a prior worth 20 objects).
  - A class the trained model lacks needs most (`r = 3`, catch-up applies).
  - A class the run dropped on purpose (a rename to nothing), a scene without its own measured run, and no
    measured run at all, are `r = U = 1`.
  - **Catch-up** (water-filling): within a camera, its lowest recall over every held-out scene among the
    classes measured on at least 20 held-out objects of the camera, and any within 0.05 of it, get `U = 2`
    until they reach the next one.
  - The queue only reads `runs.json`: a damaged one is no measured run, and is left as it is.
- **Gaps** (`need::day`, item field `need.gap`): per event, the tracked boxes (decided training boxes and
  pending strong ones) of its frames in time order; a class tracked in an earlier and a later frame, each
  within 20 s (`GAP_S`), with no box of the class on this frame at IoU >= 0.3 to the box interpolated between
  them, adds a candidate of evidence 0.5 there, weighed as missed.
- **Held-out steering** (`g_k`; item fields `heldout_day`, `heldout_boxes`, `heldout_floor`, `heldout_gain`):
  the benchmark scores a class from 20 held-out objects (`MIN_CLASS_GT`), so each cell (camera, class, scene)
  is steered to 20 held-out boxes (`HELDOUT_FLOOR`) and then to training.
  - A camera day is **held out** (`Need::heldout_day`) when `heldout-days.json` in the review folder lists it
    ([Export](export.md#export)) or the export's hash split holds it out at the default `holdout_fraction`
    (`export::hash_heldout`, the per-day rule of `assign_splits`): what the next export of the default split,
    and a training run from it, hold out.
  - They can differ only where that export looks at more than one day: its "one group on each side" guard (a
    folder whose days all fall on one side), the days it adds for a camera with fewer than two held-out days
    (held out here once that export listed them), an export of other split settings, and a training run whose
    exports hold nothing out (it splits by `training.heldout_share`).
  - The tally counts the training boxes of held-out days again, apart, per (camera, class, scene), in
    quarter-boxes like `n` (a parked box a quarter). A cell short of 20 doubles its held-out days' frames; one
    at 20 doubles its training days'.
  - On a held-out day the missed doubling, the gap candidates and the hard-negative share are off: they would
    fill the held-out set with the hard cases the camera model misses or falsely proposes, its figures would
    read low, and a rejected box there never trains.
  - **Bias:** the held-out set still leans to the frames the order serves first (rare classes, weak cells);
    each per-cell figure (`recall_cells`: `by_scene`, `by_camera`, `by_camera_scene`) stays exact over its own
    images, and the random picks (`heldout:random`, [Random picks](#random-picks)) stay the unbiased figure
    for normal traffic.
  - Without held-out steering (no steer: the walk outside the route) no day is held out and `g_k = 1`.
  - The details say *held-out day: 7 of 20 test boxes for cat · IR on this camera*, or
    *training day: cat · IR has its 20 test boxes on this camera*.
- **Steer** (`need::Steer`, `Filters.steer`, never from the query): one snapshot per request
  (`server/review/steer.rs`), handed to the index and the walk alike:
  - the recall table (cached on `runs.json`'s time and size);
  - the days `heldout-days.json` lists (cached on its time and size, read only: a newer or damaged file lists
    nothing, with a warning, and the hash split's days are held out alone);
  - a `runs.json` or `heldout-days.json` that cannot be read counts as nothing for that request and is read
    again at the next one;
  - the folder's parked spots, by the export's rules (`need::spot_obs`: reviewed frames without a pending box
    or a label off the class list, boxes at whole pixels), built on a background thread from the review
    index's rows when the folder has one (no label file read; again when they changed, at most every minute),
    neutral while a big folder's index is still building, else (a folder under 2000 frames) by a walk at most
    every 10 minutes; empty, so neutral, until the first build. A rebuild that finds the same table keeps it
    (the index's per-shard parts stay cached); a build that fails waits its interval before the next try. The
    order may shift a little when a new spot table lands. Nothing walks the folder on the request path for it.

The constants and their reasons are in `need.rs`'s first lines.

**What the details show.** The item's `need` explains the score: `score`, `visit_score`, the top `class`
(absent: an empty frame, with `empty_reviewed` and `animal_share`), its `boxes` (E_k), `camera_reviewed` /
`camera_target` (30) and `reviewed` / `target` (100) in the frame's scene, `class_reviewed` / `floor` (20),
`recall`, `heldout_gt` and `run` (or `model_lacks`), the flags `below_floor`, `catch_up`, `missed`, `gap`,
`spot`, `new_region` (these four only of boxes carrying at least a quarter of the class's weight), `new_day`,
`strong`, `expanded` with `visit_class` (the class decided in the visit that expands it), the best `evidence`,
`kept` / `proposed` when κ lowered a box of the class, and `hard_negative` / `hard_class` (with `hard_only`
when that is all the frame holds), and the held-out steering fields above. The page's details turn it into a
sentence (`assets/review-need.js`), e.g. *raccoon · back · IR: 3 boxes on this camera (3 in all, floor 20),
recall 22% on 9 held-out boxes (lowest on this camera), camera model missed it, new place in view, frame 3 of
a raccoon visit*.

#### Random picks

In the Review tab's default view, one served slot in five (`RANDOM_EVERY`) is a **random pick** (item field
`random_pick: true`). The page shows a *random pick* chip and saves the frame with `review_pick: "random"`.

What to do with one: review it like any other frame. A skipped pick is just skipped (it leaves the slot
pattern as a save does); skipping the hard ones would bias what is left. *Anything missing?* is always asked
on a random pick, whatever the preference, because these frames score models: a missed object there is a false
miss. A frame confirmed empty is not asked again (confirming it was that look).

- **The pool** is fixed by the frame's path alone: FNV-1a 64 of `bop-random-pick-v1/` (`RANDOM_SALT`) followed
  by `<scene>/<camera>/<date>/<stem>.jpg` (the item's `frame`), a multiple of 5 = in the pool
  (`recommend::in_pool`), about one frame in five. Nothing a model or a reviewer does moves a frame in or out.
  A reopened frame (a re-label disagreement) takes no random slot: it keeps its place first.
- **The slots** (`recommend::interleave`): slot `i` of the served list (0-based) is random when
  `(decided + i) % 5 == 4`, with `decided` = the counted frames reviewed or skipped (the answer's
  `counts.reviewed + counts.skipped`).
  - A random slot takes the pool frame of the lowest hash (then path); every other slot takes the next frame
    of the Recommended order above, of the frames out of the pool.
  - When one side runs out the other fills its slots; a pool frame is a random pick whichever slot it fills.
  - A save or a skip of the frame shown adds one to `decided` and takes the frame out, so every frame after it
    keeps its slot and the frames the page loaded ahead stay the ones served.
- **Only the default view** has them (`recommend::random_slots`): the Recommended order, `status=unreviewed`
  and no `scene`, `camera`, `label`, `bucket`, `auto` or `balance` filter, each of which would make the picks
  depend on what the frames show. `source` (`queue` or `all`) is allowed: it is the population the picks are
  random among. In any other view pool frames sort like the rest and are not marked. A date range turns them
  off too.
- They are random among the frames **sent to review** (the review folder's queue, or every indexed frame with
  `source=all`), not among everything the cameras saw: the collector's buckets, rate limits and dedup chose
  those first.

**Why random picks exist.** An order that always serves hard and rare frames first would fill the held-out set
(drawn from reviewed frames) with hard frames, and its scores and thresholds would stop reflecting normal
traffic. Training scores the random picks apart (`heldout:random`).

#### Most uncertain first

**Most uncertain first** (`order=uncertain`, every `auto=` filter, bulk actions, auto-label runs). Repeat-only
frames (spot edits settled every box) go last of all, even with a re-label disagreement; the rest sort by:

1. a re-label disagreement (the label file's `disagreement`, item field `relabel`);
2. more pending likely boxes (item field `likely_boxes`), so a frame with one comes before a frame with none;
3. fewer pending boxes triaged `review` (item field `auto_review`): many flagged boxes with no likely one are
   mostly false, and such a frame used to open the queue;
4. the near-threshold margin: the smallest `|top score - threshold|` over the labels of `raw` and
   `below_threshold`, in hundredths;
5. verifier disagreement (the `disagreement` bucket, or a rejected verifier candidate);
6. more suppressed boxes;
7. newest.

#### Overlap and refine orders

Under `auto=overlaps` the frames with a live suggestion come first, strongest first (item field
`overlap_strength`; `collect/labels/overlaps.rs` `strength`): drops with no other detection on the box, then
with one under 0.2, then under 0.3, then two objects, then the weak band, then the witnesses alone, each by
the zoom's score. Frames with no live suggestion follow in the order above.

Under `auto=refine` every listed frame has a live suggestion; they come strongest first by the frame's
strongest one (item field `refine_strength`, `refine::strength`: `relabel` 4, `add` 3, `verify` 2, `tighten`
1, times 1000, plus the score in thousandths; per error a wrong class costs a detector the most, then a
missing box, then a loose one), then in the order above. `refine_open` is how many of the frame's suggestions
are live (of `refine_kind` when given).

#### Balancing the dataset

`balance=` takes a comma list of `class`, `scene` and `camera` (page: Filters > **Order**,
*balance classes, scenes, cameras* or one of them; empty = the usual order, an unknown item = 400). It changes
the order only, never which frames are listed.

1. **Counts.** Over the frames the counts count (every filter but `status` and `auto`), it counts the
   **reviewed** frames per wanted class (frames with a training box of it, aliases mapped through
   `collect.classes`, unwanted classes left out), per scene and per camera. A frame with no wanted training
   class is an *empty* frame: the empty frames are one more value of the class dimension, so a dataset with no
   reviewed negatives brings empty frames up.
2. **Lack.** Each dimension then gives a frame a need of `1000 x (1 - n / most)`, rounded down, where `n` is
   the reviewed frames of the frame's value and `most` that of the most reviewed value (0 when nothing is
   reviewed yet).
3. **Score.** The class need is weighed by how sure the frame is of the class: x its confidence, the best
   score of its pending boxes of the class (an accepted or added box, or a pending one with no score, counts
   1), or of the sidecar's predictions without a label file. Reviewing a likely box of a rare class adds to
   that class; an unlikely one is mostly rejected and adds nothing, so a 0.95 truck comes before a 0.3 one.
4. **Share.** It is also weighed by the camera's kept share of the class's proposals,
   `(kept + 2) / (proposed + 2)`: of the camera's reviewed frames on which a model or auto-labeler proposed
   the class and a reviewer judged the proposal (an accepted or rejected machine box of it, a relabelled one
   by its old label; not a duplicate, an ignore region, or a box nobody judged: a dismissal, a bulk reject by
   score, a model hint the page's save rejected by default, a labelers run's parked-spot accept), those that
   kept a training box of it. A rejected proposal never adds to the class, so without it a camera that keeps
   calling a bush a bicycle would keep its frames first however often the bicycle is rejected; with no
   proposal reviewed, or all of them kept, the share is 1.
5. **Class part** = `lack x score x share`, rounded down once. A frame's class is its wanted class with the
   highest weighed need, of its boxes that are not rejected (pending ones too); ties go to fewer reviewed
   frames, then the first by name. The page's balancing note shows the score when it is under 1.
6. **Order.** The needs of the chosen dimensions add up (0..=3000) and the frames come highest first, right
   after the `overlaps`, `both` and `refine` orders and before every step of
   [Most uncertain first](#most-uncertain-first) (a re-label disagreement included) but repeat-only frames,
   which stay last (`Uncertainty::key`); equal needs keep the usual order. The counts are worked out again on
   every request, so the order follows each save.

The item carries
`balance: {score, class, class_reviewed, class_score, class_kept, class_proposed, scene_reviewed, camera_reviewed}`
(each `_reviewed` only for a dimension balanced by; `class` absent with `class_reviewed` = an empty frame;
`class_kept` / `class_proposed` only when some proposals were not kept), and the answer
`balance: {classes, empty, scenes, cameras, precision}`, the reviewed counts weighed against (`precision`:
camera -> class -> `{kept, proposed}`, absent when empty). The page shows them in the frame's details
(*balancing: truck (4 reviewed), truck on this camera: 2 of 11 proposals kept, ir (12), camera gate (30)*) and
the counts (*Reviewed frames*).

A pending box can be a false detection, so a rare class brings up its false detections too; the likely-box
order inside a need keeps real ones ahead.

## Saving, revisions and bulk accept

**Saving.** `GET /v1/review/labels` answers the file's `revision`: the first 16 hex digits of the SHA-256 of
its bytes, `""` when it is not saved yet. `POST /v1/review/labels?frame=...&revision=<rev>` saves only if the
file is still at that revision (checked and written under one lock, which auto-label runs take too); otherwise
it answers 409 `{"success": false, "conflict": true, "message": ...}` and writes nothing. Without `revision` a
save (a script's) overwrites whatever was saved meanwhile. An X-AnyLabeling import has its own check and keeps
newer work ([X-AnyLabeling](export.md#x-anylabeling)). When the folder's drive goes during a save or a bulk tool,
the answer is 503 `folder_missing`: the page keeps your edits, so save again once the drive is back.

With or without `revision`, a save never loses a label file it could not use (`labels::write_checked`):

- A file that cannot be read stays as it is, and the save answers 503. Another program may be using the file:
  try again, then check the file and its permissions.
- A file written by a newer version of Blue Onyx Prism stays as it is, and the save answers 422. Update first.
- A damaged file is kept beside the new one as `<stem>.labels.json.corrupt-<time>`, and the answer's `message`
  names it. When that copy cannot be made, the save answers 500 and changes nothing.
- A save whose labels are refused (422) changes nothing on the disk.

A box under 1 pixel inside the frame, as a model can leave at the picture's edge, is left out of a save: nobody can
see it to decide it. A frame with only such a box is therefore saved as background. One you drew, moved or gave
another class is refused.

**Bulk accept.** `POST /v1/review/accept-auto` (JSON
`{bucket?, scene?, camera?, label?, source?, dry_run, limit?}`, empty = any, `limit` 1..20000, default 500)
takes the queue with those filters, `status=unreviewed` and `auto=accept` (the accept-ready frames,
[Filters](#filters)), in queue order until `limit` frames are saved.

- `dry_run` answers `{success, eligible, limit, accepted: 0, would_accept, cannot_accept, more, boxes,
  boxes_rejected, frames}`: `eligible` frames match and `would_accept` of them would be saved, with `boxes`
  accepted and `boxes_rejected` waiting boxes rejected (unconfirmed hints, duplicates, unwanted classes); `frames`
  names the first 20. The counts come from the code that accepts. The page asks with them.
- `cannot_accept` counts the frames it looked at that it cannot accept. A frame whose boxes are all of unwanted
  classes holds nothing to accept: it is not written, its boxes keep waiting, and it does not use up `limit`, so
  such frames never hold up the ones behind them. *Reject boxes of unwanted classes*
  ([Unwanted classes](#unwanted-classes)) clears such boxes. A frame whose save fails is counted too, does use up
  `limit`, and is listed in `failed`; one the run only met past `limit` is counted, not listed.
- `more` counts the matching frames left for another run, 0 when another run would accept none. The message says
  *run it again* only when it is above 0.
- Otherwise each frame, re-checked under the lock, is saved as `reviewed` by the save rule with
  `bulk_accepted: true`: `{success, eligible, accepted, cannot_accept, more, boxes, boxes_rejected,
  failed: ["<frame>: <why>", ...], frames, message}` (at most 20 listed each).

**Reject low-scoring auto boxes.** `POST /v1/review/reject-low` (JSON
`{bucket?, scene?, camera?, label?, source?, min_score, dry_run, limit?}`, `min_score` required, 0.01..1; the
Review tab's Bulk tools, *Reject auto boxes below*) takes the unreviewed frames of those filters and rejects
their pending `source: auto` boxes scoring below `min_score` (`state: rejected`, `reason: "low_score"`).

- The frame's status, its other boxes and reviewed or skipped frames are left alone.
- `dry_run` answers `{success, eligible, boxes, rejected: 0, frames}` (frames with such boxes, the boxes on
  them).
- Otherwise each frame is re-checked under the lock:
  `{success, eligible, boxes, rejected, failed, frames, message}` (`boxes` rejected, `rejected` frames
  changed).

The auto-label chain's reject step (*Auto-label after import* in [Footage import](import.md)) is the same code
(`collect/labels/bulk.rs`), scoped to the import's frames.

## Unwanted classes

A label is **unwanted** when it maps to no class of `collect.classes` (never listed, or removed) or to a class
of `collect.hidden_classes` (the Classes card's *don't want (hide + reject)*; each a listed class,
case-insensitive).

Hiding keeps the class in the list, so exports and YOLO class ids do not change. It means "I do not review
this class":

- the Review tab leaves it out of its pickers and shortcuts and does not draw or list its boxes (nor rejected
  boxes of unlisted classes; they stay in the file), and a save from the page rejects pending model / auto
  boxes of a hidden class instead of resolving them;
- the pre-fill leaves its boxes out;
- auto-label runs leave it out of their classes (a run of hidden classes only is refused) and reject pending
  boxes of unwanted classes in every frame they write.

### When a class becomes unwanted

When `POST /v1/review/classes` makes classes newly unwanted (removed or newly hidden; the answer's
`newly_unwanted`), the server right away rejects, on every unreviewed label file of the folder under review,
the pending `model` and `auto` boxes of unwanted classes (`reason: "other_class"`; an alias of a wanted class
is renamed instead). It answers:

- `auto_rejected: {frames, boxes, relabelled, failed}`;
- `reviewed_with_unwanted: {frames, boxes, drawn, classes}`: the reviewed frames whose accepted or added boxes
  are of unwanted classes, `drawn` of those boxes drawn by hand (all zero when nothing became unwanted).

When the folder under review is missing (its drive is unplugged), the classes are saved all the same and nothing
is rejected: the answer has `folder_missing: true` and a `note` that says so. With the folder back, use
[Reject boxes of unwanted classes](#reject-boxes-of-unwanted-classes) with *Frames* set to *all collected*.

Human pending boxes are left to the reviewer. A frame whose only pending boxes were unwanted leaves
`auto=review` (and becomes accept-ready when an `accept` box remains); it stays unreviewed.

Reviewed frames are changed only on request. The page asks "N reviewed frames have M accepted boxes of X, Y.
Reject those too?" and says what becomes of them: a box drawn by hand is removed when its frame is next saved and
cannot be brought back; the others are kept as rejected. It asks:

- after a class save;
- after the reject button below;
- when the auto-label form leaves listed classes unticked (it first offers to hide them:
  *Hide and auto-reject X, Y in Review? (Cancel = only skip them in this run)*).

### Reject boxes of unwanted classes

`POST /v1/review/reject-other-class` (JSON `{bucket?, scene?, camera?, label?, source?, dry_run, limit?}`; the
Review tab's Bulk tools, *Reject boxes of unwanted classes*) takes the unreviewed frames of those filters and,
on each pending `source: model` or `source: auto` box whose label is not a wanted class in the list's
spelling:

- when the label is a wanted class under another spelling (ignoring case, or a COCO / VOC alias such as
  `pottedplant` for `potted plant`), renames it to the list's spelling (still `pending`; the old label in
  `model_label` unless only the case differs);
- otherwise rejects it (`state: rejected`, `reason: "other_class"`).

Human boxes, decided boxes, the frame's status and reviewed or skipped frames are left alone. It clears the
boxes of other classes a save would otherwise accept, which also makes a frame accept-ready when they were all
that kept it out.

- `dry_run` answers `{success, eligible, boxes, relabelled, rejected: 0, frames, reviewed_with_unwanted}`.
- Otherwise
  `{success, eligible, boxes, relabelled, rejected, failed, frames, message, reviewed_with_unwanted}` (`boxes`
  rejected or renamed, `relabelled` the renamed ones among them, `rejected` frames changed).

### Unwanted boxes on reviewed frames

`POST /v1/review/reject-unwanted-reviewed` (JSON `{dry_run, limit?}`, `limit` 1..20000, default 20000) rejects
the accepted and added boxes of unwanted classes on every reviewed label file of the folder under review
(`reason: "other_class"`; a rejected `human` box is dropped at the frame's next save). The frames stay
`reviewed`, and their remaining training boxes are all of listed classes, so they still save and export.

- `dry_run` answers `{success, eligible, boxes, drawn, classes, rejected: 0}`, `drawn` the boxes drawn by hand.
- Otherwise `{success, eligible, boxes, drawn, rejected, failed, frames, message}`; `message` says what becomes
  of the boxes, with the counts of that write.

`reject-other-class` and `reject-unwanted-reviewed` are admin routes, like `reject-low`.

## Duplicates and overlapping boxes

Two boxes on one object, or boxes that overlap. (Near-identical frames are another matter: the collector drops
them, see [Collecting frames](collect.md).)

### Reject stacked duplicates

`POST /v1/review/reject-stacked` (JSON `{bucket?, scene?, camera?, label?, source?, dry_run, limit?}`; the
Review tab's Bulk tools, *Reject stacked duplicates*) walks every label file those filters select, reviewed
frames too (`source` is checked but does not narrow it).

- **A stack** is boxes of one object (the same label, or two of car / truck / bus / van), neither rejected nor
  unwanted, at IoU >= 0.7; a chain is one stack.
- **The keeper** is the drawn box, else a reviewer-edited one (moved or given another class; another spelling
  of its class is no edit), else an accepted one, else a pending one (a hint saving would reject last), then the
  highest score.
- **The others** get `state: rejected`, `reject_reason: "duplicate"`, `difficult` off and
  `reason: "duplicate"` when they had none.
- `human` boxes are never rejected; skipped frames and frames with `overlaps_checked` are left alone; the
  frame's status and `reviewed_at` do not change.
- Nested or partly overlapping boxes (IoU >= 0.5, or the smaller >= 80% inside the larger) are never taken:
  `auto=overlaps` lists them, and any stack still left, for a reviewer.

Both `dry_run` and a run answer
`{success, eligible, boxes, rejected, failed, frames, message, overlaps_left, overlaps_left_reviewed}`
(`boxes` rejected, `rejected` frames changed, `overlaps_left` the frames `auto=overlaps` would still list once
the duplicates are gone, `overlaps_left_reviewed` the reviewed ones among them).

A save as reviewed, Shift+A and the bulk accept reject pending boxes stacked on a better one the same way. A
duplicate sits on a real object: it is left out of `hard_negatives.json`, the rejected-box count and the
per-camera repeat history.

### Suggest overlaps

`POST /v1/review/suggest-overlaps` (JSON
`{bucket?, scene?, camera?, label?, gpu?, allow_large?, again?, dry_run?, ignore_memory_check?}`; the Review
tab's *Suggest overlaps...*) queues the overlap check on the label files of the folder under review those
filters select, reviewed frames too. How the check works: [Auto-label](autolabel.md) (overlap suggestions).

- `dry_run` needs no GPU and answers `{success, frames, pairs, no_zoom, crops, answered, passed_over, no_room,
  unreadable, unread, message, memory}`.
  - `unreadable`: how many files or folders could not be read. `unread` is the sentence that says so, null
    when all could be. The page's question shows it.
  - `memory`: on Windows, `{refusal, override_label}` when a start now would be refused for memory commit,
    null when it fits or there is no crop. The page then shows *Start anyway*, which sends
    `ignore_memory_check: true`
    ([Memory commit check before a job](train.md#memory-commit-check-before-a-job-windows)).
- Otherwise it answers `{success, message, id}`, the task's id in `GET /v1/train`.

`GET /v1/review/labels` carries `overlap_live`, the indices of the frame's `overlap_suggestions` a reviewer
can act on. On the page, `e` and `r` answer them ([Keyboard](#keyboard)).

## Spots

A parked spot is a box you marked *Real, parked* (`Shift+T`): a real object that stays put, such as a parked
car. `<review folder>/spots/<camera>.json` holds a camera's parked spots: one file per camera, entries per
frame size.

- The folder sits outside the scene folders, so `layout::day_dirs`, the label walks and retention never go
  there.
- Only the service writes it, atomically under its own lock.
- A labelers run reads it once, at its start.
- A file that does not parse stops the routes that use it, and a run then gives that camera no spots this
  time, with a warning.

```json
{
  "version": 1,
  "moved_at": "2026-11-05T10:20:30.123Z",
  "parked": {
    "1920x1080": [
      {"label": "car", "bbox": [100.0, 200.0, 400.0, 420.0], "from": "2026-10-01"},
      {"label": "truck", "bbox": [900.0, 200.0, 1300.0, 500.0], "from": "2026-10-03", "retired": "2026-10-20"}
    ]
  }
}
```

- **`from`:** the date of the frame where you pressed *Real, parked*.
- **`retired`** (optional): the date the spot stopped counting, in the configured `timezone`. The entry stays
  as a record.
- **`moved_at`** (optional): when you pressed *Camera moved: forget spots* (RFC 3339, UTC). Decisions on
  frames from before it no longer count: a frame's time comes from its name, compared as an instant whether
  the name is UTC (`...Z`) or carries an offset; a name without a time counts as after the move only when its
  day folder is later than both the UTC date and the zone's date of `moved_at`.

Rejected spots are not stored: they are derived from your decisions in the label files. What a run does with
both kinds is in [Auto-label](autolabel.md) (spot memory of fixed cameras).

| Route (admin) | What it does |
|---|---|
| `GET /v1/review/spots?camera=` | parked spots, derived rejected spots (`rejections`, `last`), `moved_at`, and `live`, the number *Camera moved* would forget |
| `POST /v1/review/spots/parked` | `{frame, label, bbox}`: add a spot, from the frame's camera, size and date. The page accepts the box itself |
| `POST /v1/review/spots/retire` | `{camera, width, height, label, bbox}`: retire one spot, 404 if there is none |
| `POST /v1/review/spots/moved` | `{camera}`: retire every parked spot and set `moved_at` |

## Size floor and ignore regions

Two rules decide which real objects a model is not trained on. Both are described with the export:

- **Ignore regions** ([Ignore regions](export.md#ignore-regions)): a box you mark unsure (`t`,
  `difficult`) or reject as *Too small* is a real object kept out of training and no negative either. On this
  page such boxes are left out of the need's candidates and of the hard-negative counts.
- **Size floor** ([Size floor](export.md#size-floor), `collect.size_floor`): the Refine tab's *Too small*
  rule sets aside pending model or auto proposals under it on unreviewed frames as dismissed
  (`reason: "size_floor"`, listed by `auto=dismissed`).

## Keyboard

| Key | Action |
|---|---|
| `1`-`9`, `0` | Pick class 1-10: relabel the selected box (accepting it), else set the class of new boxes. |
| `Shift+1`-`9` | After a rejection, or on a rejected box: why it was wrong (`reject_reason`, optional): nothing there, insect / web, rain / snow, IR glare, reflection, part of the scene, other object, too small, duplicate. *Too small* is also a button on the decision card: a real object too small to label, no negative, treated like unsure. |
| `q` / `w` | Select the previous / next box. |
| `e` | Yes to the suggestion on screen. An overlap suggestion: reject the box marked `drop?` as a duplicate and keep the other (a hint saving would reject is accepted, so the object keeps a box), or for two objects keep both. Once no overlap suggestion is on screen, accept the dataset check's suggestion. |
| `r` | No to the suggestion on screen. An overlap suggestion is ignored on this visit (nothing in the file changes; doing anything else ignores it too); a dataset check suggestion is answered no and remembered. |
| `t` | Unsure: a real object you cannot name for sure (`difficult`): kept out of training, its frame goes to held-out only, ignored by the benchmark (`?!` on the box); again: not unsure. |
| `a` | Accept the selected box (keep a drawn one) and go to the next. |
| `s`, `Enter`, `Ctrl`/`Cmd`+`S` | Save & next. A box the auto-labelers flagged (`?`) needs a decision first: the save refuses it, on the page and on the server, however often it is pressed. Then it asks about boxes not checked yet and, unless turned off in Panel options, *Anything missing?*. |
| `d` | Reject the selected box (delete a drawn one) and go to the next. |
| `f` | Zoom to the selected box and follow the selection; pressed again, or after zooming or panning by hand: fit the whole frame. |
| `g` | Next frame without saving (after `Shift+G`: the frame you came from). |
| `z`, `Ctrl`/`Cmd`+`Z` | Undo. |
| `x` | Reject the selected box as a duplicate of the box it overlaps. |
| `c` | Accept likely: every likely (★) box on the frame. |
| `v` | *Enhance* (the image mode), view only: auto (bright + equalised on night / IR frames), off, bright, bright + equalised. |
| `b` | Spotlight on / off: the frame dimmed outside the selected box, the other boxes faint. |
| `Shift+A` | Accept proposals: the pending boxes saving would accept (flagged `?` boxes and hints stay pending). |
| `Shift+D` | Reject the rest: every box still undecided (`reason: rest_rejected`; these count for the repeats history and spot memory), the way to clear the unlikely boxes. |
| `Shift+X` | Every stack on the frame: keep the best box, reject the others as duplicates. |
| `Shift+G` | Back to the previous frame of this session. |
| `Shift+E` | Confirmed empty (rejects every box). |
| `Shift+T` | Real, parked: accept the selected box and remember its spot. Not on drawn boxes, people, animals or classes this build cannot place. |
| `Shift+Q` | While *Anything missing?* asks: look at each quarter of the frame in turn. |
| `Delete`, `Backspace` | Delete a drawn box, reject a model box. |
| `Esc` | No box selected (during the quarter look: the whole frame first). |
| arrows | Move the selected box 1 px (Shift: 10 px). |
| `h` (hold), `l`, `i` | Hide the boxes; labels on / off; show / put away the hidden boxes. |
| `o` | Switch the overview between the side panel and a corner of the frame; under 900 px wide, show or hide it over the frame. |
| `[` / `]` | Image brightness down / up by 10 (view only). |
| `{` / `}` | Image contrast down / up by 10 (Shift+`[` / `]`; view only). |
| `Shift+0` | *Enhance* back to auto, brightness and contrast 0. |
| `?` | Every key, in an overlay (the same list as *Keyboard* under Panel options). |

How keys behave:

- **Layouts.** The keys follow the letter a key types (`ev.key`), so they move with the keyboard layout. The
  digits follow the key's place instead (`ev.code`): on AZERTY the unshifted digit row picks a class and
  `Shift`+digit gives a reason; the number pad picks a class only while it types digits (NumLock on).
- **Once per press.** Every decision acts once per press, as do `f`, `o`, `h` and `Shift+Q`: holding the key
  does not repeat it. Every other key repeats while held (the arrows, the brackets, `q` / `w`, undo, ...).
- **Text fields.** `Ctrl`/`Cmd`+`S` and `+Z` are a text field's own while you type in one, and `Ctrl`+`Alt`
  (AltGr) never saves or undoes.
- **Changed keys.** The keys moved to the home row in this release; the page lists the old and new key once
  (*Review keys changed*) to anyone who reviewed in this browser before. On AZERTY the digits changed too:
  before, the unshifted row did nothing there and `Shift`+digit picked a class when no box took a reason.

## Related

- [Dataset file formats](../reference/file-formats.md#label-file-version-1): every field of
  `<stem>.labels.json`.
- [Auto-label](autolabel.md): the boxes the auto-labelers propose, likely / flagged / hidden boxes, spot
  memory.
- [Export](export.md#export): turning the reviewed frames into a training set.
- [Dataset check](dataset-check.md) and the [Refine tab](dataset-check.md#refine-tab):
  suggestions answered here with `e` / `r`.
- [HTTP API routes](../reference/http-api.md#routes): every `/v1/review/*` route.
- [Training overview](README.md)
