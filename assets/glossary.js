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
    oof: "Cross-validated: the confidence is picked on the other camera days (single images on public sets) and counted on the frames it never saw, so the number holds on new frames.",
    ci: "± is the 95% interval of a cluster bootstrap over camera days: the range the true value is likely in.",
    rank: "Rows that share a rank are not clearly different: the 95% interval of their paired difference includes zero.",
    fa100: "False alerts per 100 empty frames: frames with no labelled object of the counted classes on which the model reports one.",
    confidence: "The suggested confidence for this model on this device, picked on every frame for your goal (0.34 is 34% in Blue Iris).",
    p95: "95th percentile of the whole request (decode, prepare, inference, post) one image at a time: 19 in 20 frames are this fast or faster.",
    recall: "Share of the labelled objects found at the confidence shown.",
    precision: "Share of the detections that were a labelled object at the confidence shown.",
    f1: "Precision and recall with equal weight.",
    f2: "Recall counts more than precision: fewer missed objects.",
    f05: "Precision counts more than recall: fewer false alerts.",
    ap50: "Average precision over every confidence, a box counting at IoU 0.5.",
    ap50_95: "Average precision over IoU 0.5 to 0.95: rewards tight boxes too.",
    roc_auc: "How well a frame's top confidence separates frames with an object from empty ones (0.5 = chance).",
    first_load: "Compile (or cache load) plus warm-up of this model on this device when it starts.",
    cpu: "Detections compared image by image with the CPU device's, at this device's served confidence: catches a broken device path.",
    burst: "p95 under a burst of cameras triggering together (the burst test): each request timed from when it was due, queue wait included.",
    last_answer: "Burst test: from a trigger's first image being due to its last answer (p95 over the triggers), what Blue Iris waits for all of a trigger's answers.",
    low_confidence: "Too little data to cross-validate (fewer than 4 camera days or 50 labelled objects): the figures are in-sample and the interval is wide.",
    // Training and labels
    fold: "One part of a dataset check: a model trained without that part's camera days judges its frames, so it judges frames it never saw.",
    epoch: "One pass of training over every training frame.",
    heldout: "Frames kept out of training and validation, so a model's scores on them say how it does on frames it never saw.",
    siglip: "SigLIP 2, an image model that describes each frame as numbers, used here to pick frames unlike each other and to check auto-label boxes.",
    gdino: "The open-vocabulary labeler (MM-Grounding-DINO, or SAM 3 once downloaded): a model that finds objects from their class names alone, run by auto-label beside RF-DETR.",
    vlm: "A vision-language model that answers whether an auto-label box shows its class; its no ranks a box lower and never hides it.",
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
