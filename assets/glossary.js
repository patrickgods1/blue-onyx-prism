// Blue Onyx Prism: the glossary, one plain sentence per term (served from /static/; ES5, no build
// step). The one source of the text a `button.term[data-term="<key>"]` opens (PrismTip, live.js):
// templates render that button through the `term` macro (templates/ui_macros.html), scripts
// through PrismBench.term (bench-core.js; a key that is not here is shown as the text itself).
// tests/it/js_glossary.rs checks every entry is one sentence and every key a template names is
// here (a missing one would open an empty bubble).
(function (root) {
  "use strict";
  var TERMS = {
    // Benchmark
    oof: "Cross-validated: the threshold is picked on the other camera days (a frame whose camera or day is not known counts on its own) and counted on the frames it never saw, so the number holds on new frames.",
    ci: "± is the 95% interval of a cluster bootstrap over camera days: the range the true value is likely in; none with labelled objects on fewer than 2 camera days (images, where the day is not known).",
    rank: "Rows that share a rank are not clearly different (the 95% interval of their paired difference includes zero) or cannot be told apart (no interval).",
    fa100: "False alerts per 100 empty frames: frames with no labelled object of the counted classes on which the model reports one.",
    confidence: "The suggested threshold for this model on this device, the score below which its detections are dropped, picked on every frame of these images for your goal, on the classes every compared model knows (0.34 is a minimum confidence of 34% in Blue Iris); Tune & save counts every class of the model that the goal counts, so its value can differ.",
    p95: "95th percentile of the whole request (decode, prepare, inference, post) one image at a time, or in the burst test where one ran (queue wait included): 19 in 20 are this fast or faster.",
    recall: "Share of the labelled objects of every scored class on these images found at the threshold shown (the Trained models tab's Person R counts people on held-out frames only).",
    precision: "Of the boxes it reports at the threshold shown, the share that are a labelled object, counted per box, not per frame or alert.",
    f1: "Precision and recall with equal weight.",
    f2: "Recall counts more than precision: fewer missed objects.",
    f05: "Precision counts more than recall: fewer false alerts.",
    ap50: "Average precision over every confidence, a box counting at IoU 0.5.",
    ap50_95: "Average precision over IoU 0.5 to 0.95: rewards tight boxes too.",
    roc_auc: "How well a frame's top confidence separates frames with an object from empty ones (0.5 = chance).",
    first_load: "Compile (or cache load) plus warm-up of this model on this device when it starts.",
    cpu: "Detections compared image by image with the CPU device's, at this device's served threshold: catches a broken device path.",
    burst: "p95 under a burst of cameras triggering together (the burst test): each request timed from when it was due, queue wait included.",
    last_answer: "Burst test: from a trigger's first image being due to its last answer (p95 over the triggers), what Blue Iris waits for all of a trigger's answers.",
    low_confidence: "Too little data to rely on: fewer than 4 camera days or 50 labelled objects (the figures are then in-sample), or all labelled objects on one camera day; the interval is wide or missing.",
    // Stats
    fell_back: "Yes when the model runs on another device than the one configured, because the model failed to load or warm up on that device; the Device column names the one it uses.",
    dropped: "Requests answered without detections because the model had failed, its queue was full, the request timed out or its worker stopped; answers while it was still loading are not counted.",
    queue: "Requests waiting for this model now, out of the most its queue holds; a request that finds it full is answered at once without detections.",
    // Config > Server
    bind_address: "The address the server listens on: 0.0.0.0 is every network adapter of this machine, 127.0.0.1 this machine only, and the local-network rule applies either way.",
    dns_rebinding: "A trick where a web page you visit points its own name at this server, so your browser talks to the server as that page; refusing names that are not listed stops it.",
    nms_iou: "How much two boxes of one class may overlap (intersection over union, 0 to 1) before the weaker one is dropped as the same object, for YOLOv5 and YOLOv8-style models whose raw output repeats each object.",
    static_suppression: "Drops a person box that stays at the same place in 5 requests in a row of one camera (a rock or plant read as a person), so a person standing perfectly still is dropped too.",
    // Training and labels
    fold: "One part of a refine check: a model trained without that part's camera days judges its frames, so it judges frames it never saw.",
    epoch: "One pass of training over every training frame.",
    heldout: "Frames kept out of training and validation, so a model's scores on them say how it does on frames it never saw.",
    // The Trained models tab's columns (a trained model's held-out benchmark).
    person_r: "Share of the people on every held-out frame the model finds at the threshold it runs with (a box counting at IoU 0.5); the Benchmark's Recall pools every class on its images.",
    vehicle_r: "Share of the cars, trucks and buses on every held-out frame the model finds at its threshold, a car found as a truck counting.",
    speed_p50: "Median time per held-out image on the device its benchmark ran on.",
    siglip: "SigLIP 2, an image model that describes each frame as numbers, used here to pick frames unlike each other and to check auto-label boxes.",
    gdino: "The open-vocabulary labeler (MM-Grounding-DINO, or SAM 3 once downloaded): a model that finds objects from their class names alone, run by auto-label beside RF-DETR.",
    vlm: "A vision-language model that answers whether an auto-label box shows its class; its no ranks a box lower and never hides it.",
    // The Train area's counts: one definition per word, the same number wherever it shows
    // (src/server/train/next_step.rs Summary; the strip, the rail, Collect, Dataset, Refine).
    frames_collected: "Frames listed in the dataset folder's index files (collected and imported), the count Home and the Collect tab show too.",
    frames_to_review: "Unreviewed frames in the Review list, the Review tab's default list (unreviewed frames never sent to it count as not sent to review).",
    frames_not_sent: "Unreviewed frames of the dataset folder that are not in the Review list (auto-label still looks at them, and Review lists them with source all).",
    frames_reviewed: "Frames saved as reviewed in the folder under review, whether they came through the Review list or not: what an export takes.",
    boxes_reviewed: "Accepted and drawn boxes on every reviewed frame, by class in your class list (spellings of one class merged, unsure boxes and unwanted classes left out); an export can train on fewer, as it leaves out reopened frames, frames it cannot read and boxes under the size floor.",
    exports: "Export folders training is offered: the Dataset tab's exports in the training folder plus dataset folders saved on the Train tab.",
    // Review: the help line, the legend and the box chips (review.js termChip).
    hard_negative: "A rejected box kept as an example of what is not an object, so the model learns to stay quiet there.",
    label_rules: "A tight box around the visible part; parked cars are cars; a cyclist is a person box plus a bicycle box; a person in a vehicle, or an object cut by the frame's edge, only when you can still recognise it; dark frames brightened before you decide; and look over the whole frame for missed objects, the commonest error.",
    legend: "Proposed boxes are accepted on save and the dashed ones below the threshold rejected unless you accept them, likely and flagged ones wait for your answer, rejected and hidden boxes are dashed too (hidden: set aside unseen), and a check box is a dataset check's suggestion, not a box until you accept it.",
    decide: "A flagged box a save would make a label, so it needs your yes or no first.",
    to_accept: "Pending: a save accepts this box unless you reject it.",
    to_reject: "Pending below the threshold or suppressed: a save rejects it unless you accept it.",
    to_check: "Accepted or rejected before, not confirmed on this visit: a save asks about it first.",
    dup: "A second box on the same object; rejecting it as a duplicate keeps the other box.",
    overlap: "Boxes that overlap or sit inside each other without being near-identical: two objects, or one boxed twice, your call.",
    auto_accept: "Both auto-labelers agree at 0.6 or more with no objection, so a save accepts it.",
    auto_review: "The auto-labelers flagged this box for the reason given, so it needs your decision before a save.",
    likely: "An auto box scoring 0.25 or more that the VLM confirmed: it comes first, and Accept likely takes them all.",
    flagged: "An auto box the labelers are not sure of: it needs your decision before a save.",
    hidden_box: "An auto box set aside unseen (a score under 0.15, a spot you keep rejecting, or the size floor); Show hidden brings it back, and accepting it makes it a label.",
    unsure: "A real object you cannot name for sure: kept out of training, its frame held out only, ignored by the benchmark.",
    // No page names this one yet: the box list's "seen" chip is a plain chip (a tap on a row
    // selects its box), and the card's spot line says the same in words.
    seen: "How often you accepted (✓) or rejected (✗) a box at this spot on this camera before."
  };
  root.PrismGlossary = {
    TERMS: TERMS,
    text: function (key) { return Object.prototype.hasOwnProperty.call(TERMS, key) ? TERMS[key] : ""; }
  };
})(typeof globalThis !== "undefined" ? globalThis : window);
