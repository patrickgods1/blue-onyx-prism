// Review tab (/train/review): one frame at a time from GET /v1/review/next, its boxes from
// GET /v1/review/labels, drawn on a canvas; decisions saved with POST /v1/review/labels
// (with the loaded `revision`; a 409 means someone else saved the frame meanwhile). From a save
// until the next frame is on screen the page is locked (review-lock.js): a refused save keeps its
// frame and its edits, a save without an answer is given up on after a time (`cur.sent`).
// Filters (bucket, scene, camera, class, auto, status, source) go to /v1/review/next as query
// params; they start from the page's own URL (a deep link such as ?auto=overlaps), stay in it, and
// fold to the one-line summary above the frame, whose "Auto-label these frames" link passes them
// on. The canvas edits boxes (draw, select, move, resize, nudge) under a zoom / pan view; its buffer
// is its CSS size x devicePixelRatio (the frame's size is FW x FH), so the 1 px box lines drawn
// just outside each box are sharp at any zoom. The overview shows the whole frame and the part in
// view (two columns: at the top of the side panel, or in a corner of the frame, {overview}). Two
// columns put the HUD (the progress, then the frame's facts) over the frame and the view buttons
// under it; the side panel's width is dragged on its left edge (kept per viewer). The View menu's
// Brightness and Contrast ({darker} {brighter}, {flatter} {steeper}) and the image mode ({image})
// change the view only (viewSource). Keys are named here by their action in braces: review-keys.js
// holds the one table that maps them to keys.
// Parts in files of their own, loaded before this one (each gets what it needs from here): a job
// followed above the frame and the Bulk tools (review-bulk.js), the session pace (review-pace.js),
// the key table, the `?` overlay, the key resolver and the "Keys changed" notice (review-keys.js),
// the drafts' decisions (review-draft.js), the view-only image setting (review-view.js), the
// camera's repeats and spots (review-spots.js), the side panel's width (review-panel-width.js), the
// filters (review-filters.js), Rescan folder (review-rescan.js) and the lock of a save
// (review-lock.js); the pure rules (review-rules.js, review-touch.js, review-need.js); the shared
// DOM and fetch helpers
// (assets/dom.js). The overlap check's stored suggestions show on the frame, and {suggest-yes}
// accepts the one on screen ({suggest-no} ignores it on this visit). The dataset check's
// suggestions (`labels.refine`, `refine_live`; Auto filter "dataset check suggestions",
// `auto=refine[&refine_kind=]`) come after them, one at a time, strongest first: drawn on the frame
// (a dashed proposed box, or the box they are about marked and selected), {suggest-yes} accepts and
// {suggest-no} says no (R.answerRefine), saved with the frame by the ordinary save. An accepted add
// stays selected for adjusting, and {suggest-yes} again (Accept box) brings the next suggestion
// (R.adjustingBox). A labelers run sorts its new boxes into tiers (training/autolabel/triage.rs):
// dismissed ones (state rejected, reason auto_dismissed or, at a spot the reviewer rejected,
// spot_dismissed; the Refine tab's size floor rule adds size_floor) are left off the frame and the
// list until {hidden} shows them, likely ones come first and {accept-likely} accepts them, the
// other flagged ones are drawn quieter.
// {park} accepts a real object that stays put and remembers its spot (POST
// /v1/review/spots/parked); later runs accept it there. GET /v1/review/spots feeds the card's line,
// and Panel options has "Camera moved: forget spots" (POST /v1/review/spots/moved).
// The folder form posts JSON to /v1/review/folder; a new folder reloads the page. Export, X-AnyLabeling
// import and the class list are on the Dataset tab (train-dataset.js).
// Classes: GET /v1/review/class-catalog feeds the class pickers (class-picker.js): the Class
// filter (label=a,b) and "Show boxes of" (display only). Unwanted classes
// (hidden, or not in the list) are what the reviewer does not review: pickers, the new-box class
// select and the 1-0 keys leave the hidden ones out, the canvas / box list / stepping skip boxes
// of hidden classes and rejected boxes of unlisted ones (they stay in the file; a save rejects
// pending proposals of hidden classes), and the server rejects their pending boxes when a class
// becomes unwanted. When the reject button leaves reviewed frames with accepted boxes of unwanted
// classes, the page asks, then POST /v1/review/reject-unwanted-reviewed. Class ids never change.
// A save goes on in place: GET /v1/review/next?after=<saved>&then=<the frame that was next> lands on
// that frame (and its place) rather than the queue's start; a counts refresh passes `then` = the
// frame on screen. The next frame's image and labels are fetched ahead (prefetch) and a frame is
// shown only once its image is decoded. The layout is still from frame to frame (a HUD of fixed
// slots, a frame box of one size, the side panel's foot pinned, one-column docks of one height):
// setHud, sizeStage, revealFrame.
// No inline handlers (CSP): everything is wired here or in the review-*.js parts it initialises;
// server values come from data-*.
(function () {
  'use strict';
  var root = document.getElementById('review');
  if (!root) return;
  var classes = [];
  try { classes = JSON.parse(root.getAttribute('data-classes') || '[]'); } catch (e) { classes = []; }
  var CP = window.ClassPicker || null;
  var CU = CP ? CP.util : null;
  var hiddenClasses = [];  // collect.hidden_classes: not offered by the pickers and shortcuts
  // The labels "Real, parked" may mark (the labels answer's `parkable`: the server's
  // `statics::may_be_static`, never a person or an animal; the route refuses the others). Null
  // from a server that does not send it: every label, as before.
  var parkable = null;
  function canPark(label) { return !parkable || parkable.indexOf(label) >= 0; }
  var sizeFloor = null;    // collect.size_floor {px, input} of the labels answer; null = off
  var catalog = null;      // GET /v1/review/class-catalog
  var shownLabels = [];    // "Show boxes of": empty = every box
  // The pure rules (review-rules.js, tested against their Rust twins by tests/it/js_rules.rs).
  var R = window.ReviewRules;
  // The keys (review-keys.js): `K.fill` names an action's key in a sentence, `K.label` in a hint.
  var K = window.ReviewKeys;
  var resolved = R.resolved, isDismissal = R.isDismissal, endDismissal = R.endDismissal;
  var iou = R.iou, sameObject = R.sameObject;
  var markRejected = R.markRejected, markDuplicate = R.markDuplicate;

  // Shared helpers (dom.js): `api` rejects with an Error that keeps the answer (`status`,
  // `conflict`, the JSON `body`).
  var el = PrismDom.el, report = PrismDom.report;
  var api = PrismFetch.json, postJson = PrismFetch.postJson;

  var $ = function (id) { return document.getElementById(id); };
  var canvas = $('rv-canvas');
  var ctx = canvas.getContext('2d');
  var filtersForm = $('rv-filters');
  var classSel = $('rv-class');
  var boxList = $('rv-boxes');
  var emptyBox = $('rv-empty');
  var msg = $('rv-msg');
  var fitBtn = $('rv-fit');
  var zoomText = $('rv-zoom');
  var zoomOutBtn = $('rv-zoom-out'), zoomInBtn = $('rv-zoom-in');   // the tool row's - and + (mouse)
  var likelyBar = $('rv-accept-likely');
  // The HUD (setHud): one element per value, each in a slot of a fixed size, over the frame (one
  // column: two rows; two columns: one row, the progress first, style.css).
  var hud = root.querySelector('.rv-hud');
  var hudEl = {
    pos: $('rv-hud-pos'), done: $('rv-hud-done'), meter: $('rv-hud-meter'), todo: $('rv-hud-todo'),
    camera: $('rv-hud-camera'), scene: $('rv-hud-scene'), time: $('rv-hud-time'), pace: $('rv-hud-pace')
  };
  var detailsPace = $('rv-details-pace');
  // The box the frame keeps its place in (one size for every frame; sizeStage on one column).
  var frameBox = canvas.closest('.rv-frame-box');
  var saveBtn = $('rv-save');
  var grid = canvas.closest('.review-grid');

  // Per-viewer preferences in localStorage `bop.review.<key>` (browser storage may be off: then
  // the defaults, and nothing is kept). pref / setPref: a switch ('1' / '0'); prefText /
  // setPrefText: the text as stored (null: none); prefJson / setPrefJson: a JSON value (null: none
  // or unreadable).
  function prefText(key) {
    try { return window.localStorage.getItem('bop.review.' + key); } catch (e) { return null; }
  }
  function setPrefText(key, text) {
    try { window.localStorage.setItem('bop.review.' + key, text); } catch (e) { /* not kept */ }
  }
  function pref(key, dflt) {
    var v = prefText(key);
    return v == null ? dflt : v === '1';
  }
  function setPref(key, on) { setPrefText(key, on ? '1' : '0'); }
  function prefJson(key) {
    try { return JSON.parse(prefText(key) || 'null'); } catch (e) { return null; }
  }
  function setPrefJson(key, value) { setPrefText(key, JSON.stringify(value)); }
  // Someone who reviewed here before: a `bop.review.*` setting was kept (read before this page
  // keeps any). Only they are told the keys changed (K.init's notice, its flag the pref
  // NOTICE_PREF); a new reviewer never is.
  var NOTICE_PREF = 'keys-v2';
  var reviewedBefore = (function () {
    try {
      var s = window.localStorage;
      for (var i = 0; i < s.length; i++) {
        var k = s.key(i);
        if (k && k.indexOf('bop.review.') === 0 && k !== 'bop.review.' + NOTICE_PREF) return true;
      }
    } catch (e) { /* no storage: nothing kept, nobody to tell */ }
    return false;
  }());

  // The decision bar (the selected box's question) above the box list, and what only some boxes
  // have (reasons, duplicate, spot, the class grid, stack tools) after the card, so the answers in
  // it keep their place.
  var decide = $('rv-decide');
  var decideMore = $('rv-decide-more');
  // "Show N hidden", right under the card.
  var boxTools = $('rv-box-tools');
  // "Zoom to box" and the view-only image setting ({image}), next to Zoom / Fit.
  var zoomBoxBtn = $('rv-zoombox');
  var imgBtn = $('rv-imgmode');
  // Back ({prev-frame}) and the keys overlay ({keys}) in the Save row.
  var backBtn = $('rv-back');
  var keysBtn = $('rv-keys-open');
  // The session line (pace, acceptance, time; a break note) under the message line.
  var sessionLine = $('rv-session');
  // "Ask about missed objects" and "Camera moved: forget spots" in Panel options (the collapsed
  // part at the panel's foot, with "Show boxes of", "Class for new boxes" and the key table).
  var missingBox = $('rv-ask-missing');
  $('rv-camera-moved').addEventListener('click', function () { cameraMoved(); });
  // The keys overlay.
  var keysDialog = $('rv-keys-dialog');
  // The overview: the whole frame, its boxes and the part the frame shows (placeLayout puts it in
  // the side panel or a corner of the frame; one column over the frame).
  var overview = $('rv-overview');
  // Two columns: the side panel's top holds the overview's slot (the side layout, placeLayout).
  var sideTop = $('rv-side-top'), ovSlot = $('rv-ov-slot');
  var stage = canvas.closest('.review-stage');
  // One column: the selected box's main answers in the bar at the screen's foot while boxes still
  // need a decision (renderDecision); empty and hidden otherwise. A child of the grid, not of the
  // panel: stuck to the foot of the screen it may not rise above its container's top, and the
  // panel starts low on a short screen.
  var decideBar = $('rv-decide-bar');
  // The bar's head (pinned with it): the selected box, the frame's progress as a line along the
  // bar's top edge and a count; the answers under it.
  var barHead = decideBar.querySelector('.rv-bar-head');
  var barBtns = decideBar.querySelector('.rv-bar-btns');

  var cur = null;      // answer of GET /v1/review/labels (with `revision`)
  var img = null;       // the frame image
  var selected = -1;    // index into cur.labels.boxes
  var undo = [];        // snapshots of cur.labels
  var dirty = false;
  var gesture = null;   // the pointer gesture in progress (see the canvas input section)
  var fingers = {};     // pointerId -> canvas point of each finger down on the frame (touch only)
  var drawMode = false; // the Draw toggle (touch UI): a finger's drag draws, taps set corners
  var taps = null;      // two-tap box in progress {kind: 'draw' | 'redraw', first: frame point, idx}
  // The lock of a save (review-lock.js). Its line lies over the frame, which dims (style.css
  // `rv-locked`; one column: over the bars, in sight wherever the page is scrolled); Save & next
  // looks busy, at the same size. Read out once: the save's message says the rest.
  var lockLine = $('rv-lock');
  var lock = window.ReviewLock.init({
    root: root, doc: document,
    holds: function (ev) { return /^(pan|hide)$/.test(K.resolve(ev)); },
    show: function (text) {
      lockLine.setAttribute('aria-live', text && lockLine.textContent ? 'off' : 'polite');
      lockLine.textContent = text;
      root.classList.toggle('rv-locked', !!text);
      [saveBtn, root.querySelector('.rv-nav-save')].forEach(function (b) {
        if (!b) return;
        b.classList.toggle('rv-busy', !!text);
        if (text) b.setAttribute('aria-busy', 'true'); else b.removeAttribute('aria-busy');
      });
    }
  });
  // The view: zoom, the frame point at the canvas's top left; `follow`: Zoom to box (each box is
  // zoomed to); `custom`: zoomed or panned by hand since (the next box is zoomed to: followTarget).
  var view = { z: 1, ox: 0, oy: 0, follow: false, custom: false };
  // The frame's size in frame pixels (box coordinates and the view's units; the canvas's buffer is
  // its CSS size x devicePixelRatio, syncBuffer). Before the first frame, the canvas's own.
  var FW = 640, FH = 360;
  var hideBoxes = false;               // {hide} held
  var showTags = true;                 // {labels} toggles
  var spotlight = pref('spotlight', true);   // {spotlight}: veil the frame and dim the other boxes
  var ovLayout = 'side';                     // the overview on two columns: 'side' panel or 'corner'
  if (prefText('ov-layout') === 'corner') ovLayout = 'corner';
  var ovNarrow = pref('ov-narrow', false);   // one column: the overview shown over the frame ({overview})
  try { window.localStorage.removeItem('bop.review.list'); } catch (e) { /* the gone list fold's switch: harmless if kept */ }
  var hoverIdx = -1;                   // the box under the pointer (its tag shows in full)
  var hoverEdge = null;                // the selected box's edge under the mouse ('n', 'se', ...)
  var classGrid = false;               // the decision bar's "It's a..." class buttons open
  var dismissedOn = false;             // {hidden}: this frame's dismissed boxes are shown
  var spaceDown = false;               // Space held: left-drag pans
  var overCanvas = false;
  var guard = null;                    // {frame, count}: the save that warned about review boxes
  var emptyBackup = null;              // {frame, boxes}: the boxes before "Confirmed empty"
  var upcoming = [];                   // the next frames of the queue (prefetch)
  var prefetchImg = null;
  var seenLabels = [];                 // classes the queue saw (Class filter)
  var lastNudge = null;                // {i, t}: arrow nudges in a row share one undo step
  var labelPicker = null;
  var backStack = [], fwdStack = [];   // frames left by Back ({prev-frame}) / by moving on, for both
  var missingAsked = null;             // the frame "Anything missing?" was asked on
  var askMissing = pref('askMissing', true);
  var quarter = -1;                    // {quarter} while "Anything missing?" is open: the quarter shown
                                       // (0..3, ReviewTouch.quarterView), -1 the whole frame
  var quarterFollow = false;           // view.follow before the look (restored after it)
  var frameStart = 0;                  // when the frame was loaded (session pace)
  var servedBoxes = [];                // the frame's boxes as served (session box count)
  // The box tags, as draw() sized them: font size `dev`, padding `pad` and height `h` in the
  // buffer's pixels, that height in frame px (`th`, for tagTop) and the font.
  var tg = { dev: 12, pad: 4, h: 16, th: 16, font: '12px system-ui, sans-serif' };
  // View's Label size (CSS px, ReviewTouch.tagSize), kept per viewer.
  var tagSize = window.ReviewTouch.tagSize((function () {
    var v = prefText('tag-size');
    return v == null ? NaN : parseFloat(v);
  }()));
  var dups = { groups: [], of: {}, overlaps: [], near: {} };   // dupGroups, as of the last render
  var suggestions = [];                // liveSuggestions, as of the last render
  var refineCur = null;                // R.refineCurrent ({l, k, n}), as of the last render
  var refinePutOff = [];               // keys (R.refineKey) put off with Later on this visit
  var overlapsIgnored = [];            // overlap suggestions ({suggest-no}) ignored on this visit
  var refineDoneOn = null;             // the frame whose last dataset check suggestion was answered
  // Under the card once the last suggestion is answered: no suggestion left is not a complete frame.
  var REFINE_MISSES = 'The check finds some errors, not all: small, dark or partly hidden objects most often slip past it.';

  var COLORS = {
    pending: '#e8d000', review: '#ffa000', unlikely: '#ffa000', likely: '#14d6b0', hint: '#f08c00', accepted: '#2e9e4f',
    added: '#1f6fe0', rejected: '#e53935', sugDrop: '#ff3df0', sugKeep: '#00e5ff', ghost: '#b26bff'
  };
  // Up to 16x: a frame pixel 16 CSS px or more wide, sharp (draw), to line a box up with an edge.
  var MAX_ZOOM = 16;
  // The quarter look's share of the frame's width and height: neighbours overlap by 10%, so an
  // object on a centre line is whole in one quarter.
  var QUARTER_SHARE = 0.55;
  var HANDLE_CSS = 5;   // half size of a touch resize handle, CSS pixels
  var HANDLE_OUT_CSS = 3;   // from a box's edge to a touch handle's square: past the selection's lines
  var GRAB_CSS = 6;     // mouse: an edge of the selected box takes a press this far outside it
                        // (and inside, up to a third of the shorter side), CSS pixels (handleAt)
  var CLICK_CSS = 4;    // a pointer that moves less than this is a click
  var TAP_CSS = 10;     // the same for a finger, which is never still
  var TAP_NEAR_CSS = 14; // a tap this close to a box selects it (tiny boxes are smaller than a finger)
  var MIN_BOX = 3;      // frame pixels
  var DISMISS_SCORE = 0.15;   // training/autolabel/triage.rs

  // The status line's keys, in the words of the buttons (no keyboard on a touch screen).
  // The key side is written with `{action}` placeholders (K.fill), as the status lines are.
  var TOUCH_WORDS = [
    [' ({undo} undoes)', ' (Undo takes it back)'], [': {save} saves.', ': Save & next saves.'],
    ['{accept} accepts, {reject} rejects, {reject-rest} rejects the rest', 'answer each, or Reject the rest'],
    ['{accept} keeps, {reject} rejects, or save again', 'answer each, or save again'], [' ({accept} keep / accept, {reject} reject)', ''],
    ['{next-box} selects one', 'tap one'], ['click one, then {accept} accepts it, {reject} rejects it; {hidden} puts them away', 'tap one, then answer it'],
    ['{next-frame} returns, {save} saves it and returns', 'Next returns, Save & next saves it and returns'],
    ['{keep-best} clears every stack', 'Reject stacked dups (under the question) clears every stack'],
    ['{accept-proposals} accepts every proposal', 'Accept proposals accepts every proposal']
  ].map(function (w) { return [K.fill(w[0]), w[1]]; });

  // The message slot under the side panel: one line in the same place always (the full text in its
  // title), green for a save (`ok`), red for an error. After MSG_DIM_MS a message (not an error) dims
  // in place: nothing moves when it comes or goes. A message longer than the line opens over the
  // panel above it (`rv-msg-open`: a copy of the line, `.rv-msg-full`, out of the flow, grows upward
  // from the slot, so nothing moves, not even the line, and the buttons under the slot stay
  // uncovered) until the next key, tap or frame, or MSG_OPEN_MS; it dims once it is back on its
  // line. The content sits in one inner line (`msgLine`); the copy's buttons (Reload frame) press
  // the line's.
  var MSG_DIM_MS = 4000, MSG_OPEN_MS = 8000;
  var msgTimer = null, msgOpenTimer = null, msgDim = false;
  function msgLine() {
    var line = msg.querySelector(':scope > .rv-msg-in');
    if (!line) { line = el('span', 'rv-msg-in'); msg.appendChild(line); }
    return line;
  }
  var msgHere = null;   // set while the message is an error about the frame on screen: {text, btns} (sayHere)
  // `text` may name keys as `{action}` (K.fill). `btn`: a button after it, or a list of them.
  function say(text, isError, ok, btn) {
    msgHere = null;
    if (text) text = K.fill(text);
    if (text && noHover.matches) TOUCH_WORDS.forEach(function (w) { text = text.replace(w[0], w[1]); });
    closeMsg(true);
    msgSeq++;
    msg.textContent = '';
    if (text) msgLine().appendChild(el('span', 'rv-msg-text', text));
    [].concat(btn || []).forEach(function (b) { msgLine().appendChild(b); });
    msg.title = text || '';
    msg.className = 'form-msg' + (isError ? ' error-text' : (ok ? ' ok-text' : ''));
    if (msgTimer) clearTimeout(msgTimer);
    msgDim = false;
    msgTimer = text && !isError ? setTimeout(function () {
      msgTimer = null;
      msgDim = true;
      if (!msg.classList.contains('rv-msg-open')) msg.classList.add('rv-msg-old');
    }, MSG_DIM_MS) : null;
    if (text) fitMsg();
  }
  // An error about the frame on screen (its save): it goes when the frame goes (loadFrame, runNext).
  function sayHere(text, btn) {
    say(text, true, false, btn);
    msgHere = { text: text, btns: [].concat(btn || []) };
  }
  // The result of something else: after such an error and its button, not instead of them (a text
  // that is there already once; its button all the same).
  function sayToo(text, isError, btn) {
    if (!msgHere) say(text, isError, false, btn);
    else sayHere(msgHere.text + (msgHere.text.indexOf(text) < 0 ? ' ' + text : ''), msgHere.btns.concat(btn || []));
  }
  // Opens the message when its line cuts it: in place over its line; or while the line is out of
  // sight (msgUnseen), then just above the bars at the screen's foot (`rv-msg-float`, style.css). A
  // save's green note is no warning: out of sight, it is not shown.
  function fitMsg() {
    var t = msg.querySelector('.rv-msg-text');
    if (!t || msg.classList.contains('rv-msg-open')) return;
    var line = msgLine();
    var unseen = msgUnseen();
    if (unseen && msg.classList.contains('ok-text')) return;
    if (t.scrollWidth <= t.clientWidth + 1 && line.scrollWidth <= line.clientWidth + 1 && !unseen) return;
    var full = el('div', 'rv-msg-full');
    var copy = line.cloneNode(true);
    var mine = line.querySelectorAll('button'), theirs = copy.querySelectorAll('button');
    Array.prototype.forEach.call(theirs, function (b, n) {
      b.addEventListener('click', function (ev) { ev.stopPropagation(); if (mine[n]) mine[n].click(); });
    });
    full.appendChild(copy);
    msg.appendChild(full);
    msg.classList.add('rv-msg-open');
    msg.classList.toggle('rv-msg-float', unseen);
    msg.classList.remove('rv-msg-old');
    msgOpenTimer = setTimeout(function () { msgOpenTimer = null; closeMsg(); }, MSG_OPEN_MS);
  }
  // One column: the message line is under the bars at the screen's foot (a phone on its side lands
  // with the frame over them) or scrolled off screen, so a message there would go unseen.
  function msgUnseen() {
    if (!oneColumn || !oneColumn.matches || document.documentElement.classList.contains('kb-open')) return false;
    var r = msg.getBoundingClientRect();
    if (!r.height) return false;
    return r.top < 0 || r.bottom > screenFoot() + 1;
  }
  // Where the screen ends for the page's content: one column, the top of the bars at its foot.
  function screenFoot() {
    var foot = window.innerHeight;
    var row = oneColumn && oneColumn.matches && moreRow && moreRow.getBoundingClientRect();
    if (row && row.height) foot = Math.min(foot, row.top);
    return foot;
  }
  // A sentence the card's note may say too (no box selected: "Anything missing?", what saving
  // does) goes to the message line unless that note says it and is in sight: one sentence in one
  // place, the line kept for what an action did. Both are filled the same way (K.fill, the same
  // touch wording). Call after the card is drawn (refresh, select).
  function sayNote(text) {
    var note = !boxes()[selected] && decide && decide.querySelector('.rv-q-note');
    var r = note && note.textContent && text.indexOf(note.textContent) >= 0 && note.getBoundingClientRect();
    say(r && r.height && r.top >= 0 && r.bottom <= screenFoot() + 1 ? '' : text);
  }
  // Back to one line (`quiet`: a new message comes, no dimming).
  function closeMsg(quiet) {
    if (msgOpenTimer) { clearTimeout(msgOpenTimer); msgOpenTimer = null; }
    if (!msg.classList.contains('rv-msg-open')) return;
    msg.classList.remove('rv-msg-open', 'rv-msg-float');
    var full = msg.querySelector('.rv-msg-full');
    if (full) full.remove();
    if (!quiet && msgDim) msg.classList.add('rv-msg-old');
  }
  // The next key or tap closes an open message: before what it does says something new. A tap on a
  // button the message carries acts first (the message moves when it closes).
  document.addEventListener('keydown', function () { closeMsg(); }, true);
  document.addEventListener('pointerdown', function (ev) {
    if (!msg.classList.contains('rv-msg-open')) return;
    if (ev.target && ev.target.closest && ev.target.closest('#rv-msg button')) return;
    closeMsg();
  }, true);
  var msgSeq = 0, msgSeqAtClick = -1;
  msg.addEventListener('click', function () { msgSeqAtClick = msgSeq; }, true);
  msg.addEventListener('click', function (ev) {
    if (ev.target && ev.target.closest && ev.target.closest('button') && msgSeq === msgSeqAtClick) closeMsg();
  });

  // ---- state helpers ------------------------------------------------------------------------

  // The labels answer on screen, for the parts in files of their own (it changes from frame to frame).
  function current() { return cur; }

  function boxes() { return cur ? cur.labels.boxes : []; }

  // The undo step of an edit, taken before it.
  function snapshot() {
    endDrag();
    pushUndo();
  }

  function pushUndo() {
    if (!cur) return;
    undo.push(JSON.stringify({ labels: cur.labels, selected: selected }));
    if (undo.length > 200) undo.shift();
    dirty = true;
  }

  // Any other edit, and any key but save and the held ones, ends a running move / resize where it
  // is, a finished undo step under the edit's own: while one runs, its step is the last one
  // (abortGesture takes that off again). `show`: nothing after it surely draws the box as it is now.
  function endDrag(show) {
    var g = gesture;
    if (!g || (g.mode !== 'move' && g.mode !== 'resize')) return;
    gesture = null;
    if (!g.snapped) return;
    boxes()[g.idx].bbox = boxes()[g.idx].bbox.map(round1);
    if (show) refresh();
  }

  // A pending model box saving rejects unless accepted (suppressed, below threshold, ...).
  function isHint(b) { return b.state === 'pending' && resolved(b) === 'rejected'; }

  // A pending box the auto-labeler flagged: triage `review`, or it names another class (never
  // one of an unwanted class: it is not shown).
  function isReview(b) {
    return b.state === 'pending' && !isUnwanted(b) &&
      (b.triage === 'review' || (!!b.auto_label && b.auto_label !== b.label));
  }

  // A flagged box a save would make a label: it needs a decision first. Twin of
  // `labels::needs_decision`, which refuses the save.
  function mustDecide(b) { return isReview(b) && resolved(b) === 'accepted'; }

  // Set aside by a labelers run for its score or its spot, or by the size floor rule (Refine tab,
  // Too small); nobody judged it (labels::LabelBox::is_dismissed).
  function isDismissed(b) { return b.state === 'rejected' && isDismissal(b.reason); }

  // Why a dismissed box is hidden, for the card and the box row.
  function hiddenWhy(b) {
    if (b.reason === 'size_floor') return 'hidden: under the size floor';
    if (b.reason !== 'spot_dismissed') return 'hidden: score below ' + DISMISS_SCORE;
    var n = b.spot_rejections;
    return 'hidden: you rejected this spot ' + (n ? n + ' time' + (n === 1 ? '' : 's') : 'before');
  }

  // Dismissed and not shown just now.
  function isPutAway(b) { return isDismissed(b) && !dismissedOn; }

  // Not drawn, listed or stepped through.
  function isOff(b) { return isUnwanted(b) || isPutAway(b); }

  function dismissedCount() {
    return boxes().filter(function (b) { return isDismissed(b) && !isUnwanted(b); }).length;
  }

  // A pending box the labelers think is real (`likely`: a score and a VLM yes).
  function isLikely(b) { return b.state === 'pending' && !!b.likely && !isUnwanted(b); }

  // A flagged auto box on a frame a run sorted into tiers. Files of older runs have no tiers, so
  // their flagged boxes keep their full look.
  function isUnlikely(b) {
    return isReview(b) && !b.likely && b.source === 'auto' &&
      boxes().some(function (x) { return x.likely || x.audit || isDismissed(x); });
  }

  // What a box shows as: the state, with pending split by tier, review, what saving makes of it.
  function look(b) {
    if (b.state === 'pending') {
      if (isLikely(b)) return 'likely';
      if (isReview(b)) return isUnlikely(b) ? 'unlikely' : 'review';
      return isHint(b) ? 'hint' : 'pending';
    }
    return b.state;
  }

  // The mark before a box's number: likely, or flagged.
  function markOf(b) { return isLikely(b) ? '★ ' : (isReview(b) ? '? ' : ''); }

  // The box `d` (1 or -1) steps from the selected one, wrapping, past the unwanted boxes (not
  // shown); -1 when none is shown.
  function stepShown(d) {
    var bs = boxes();
    for (var k = 1; k <= bs.length; k++) {
      var j = ((selected < 0 && d < 0 ? 0 : selected) + d * k + bs.length * 2) % bs.length;
      if (!isOff(bs[j])) return j;
    }
    return -1;
  }

  function reviewCount() { return boxes().filter(isReview).length; }

  // The first flagged box, a likely one before the others.
  function firstReview() {
    var bs = boxes(), i;
    for (i = 0; i < bs.length; i++) if (isLikely(bs[i]) && isReview(bs[i])) return i;
    for (i = 0; i < bs.length; i++) if (isReview(bs[i])) return i;
    return -1;
  }

  // A decided box (accepted, rejected, drawn) not looked at on this visit of the frame: the
  // check pass steps through them once nothing is pending. `_checked` is page-only (not saved).
  // A dismissed box only while shown (isShown): nobody asked to judge it.
  function isUnchecked(b) {
    return b.state !== 'pending' && !b._checked && isShown(b);
  }

  function uncheckedCount() { return boxes().filter(isUnchecked).length; }

  function undecidedCount() {
    return boxes().filter(function (b) { return b.state === 'pending' && !isUnwanted(b); }).length;
  }

  // The box to look at after `i` (an index; wrapping; -1 for the first): the next likely box, else
  // the next review box, else the next pending one, else (the check pass) the first unchecked
  // decided one, else -1.
  function nextUndecided(i) {
    var bs = boxes();
    var tests = [isLikely, isReview, function (b) { return b.state === 'pending' && !isUnwanted(b); }];
    for (var t = 0; t < tests.length; t++) {
      for (var k = 1; k <= bs.length; k++) {
        var j = (i + k + bs.length) % bs.length;
        if (j !== i && tests[t](bs[j])) return j;
      }
    }
    for (var c = 0; c < bs.length; c++) if (c !== i && isUnchecked(bs[c])) return c;
    return -1;
  }

  // Where the frame's review stands, after a decision moved the selection on.
  function sayProgress() {
    // One column: the bar at the screen's foot says it (a status line under the card that changes
    // with every answer is one more thing for the page to jump to).
    if (deciding()) { say(''); return; }
    var u = undecidedCount(), c = uncheckedCount();
    if (u) say(u + ' box(es) still undecided.');
    else if (c) say('Check pass: ' + c + ' accepted / rejected box(es) left to double-check ({accept} keep / accept, {reject} reject).');
    else sayNote('Every box decided and checked: ' + saveSays(noHover.matches));
  }

  function fmtScore(s) { return (typeof s === 'number') ? s.toFixed(2) : ''; }

  // The classes Review offers: the list minus the hidden ones.
  // Hidden names compare as R.isHiddenClass does (case-insensitive), everywhere: a class the
  // canvas hides must not stay on a picker or a 1-0 key.
  function visible() { return classes.filter(function (c) { return !isHiddenClass(c); }); }

  // A "don't want" class (collect.hidden_classes; case-insensitive).
  function isHiddenClass(label) { return R.isHiddenClass(label, hiddenClasses); }

  // A box of an unwanted class (R.isUnwanted): not drawn, listed or stepped through.
  function isUnwanted(b) { return R.isUnwanted(b, classes, hiddenClasses); }

  // "Show boxes of": a box of another class is dimmed (display only; saving keeps every box).
  function isShown(b) {
    return !isOff(b) && (!shownLabels.length || shownLabels.indexOf(b.label) >= 0);
  }

  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

  function round1(v) { return Math.round(v * 10) / 10; }

  // Stacked and overlapping boxes (R.dupGroups). `list`: other boxes than the frame's own.
  function dupGroups(list) { return R.dupGroups(list || boxes(), classes, hiddenClasses); }

  // The box of `i`'s stack it is compared with: the keeper, or (for the keeper) the most
  // overlapping other one. Outside a stack, the box it overlaps most.
  function dupPartner(i) {
    var g = dups.of[i];
    if (!g) return dups.near[i] != null ? dups.near[i] : -1;
    if (g.keeper !== i) return g.keeper;
    var bs = boxes(), best = -1, bi = -1;
    g.members.forEach(function (k) {
      if (k === i) return;
      var v = iou(bs[i].bbox, bs[k].bbox);
      if (v > bi) { bi = v; best = k; }
    });
    return best;
  }

  // ---- overlap suggestions ------------------------------------------------------------------

  // The suggestions a reviewer can act on now (R.liveSuggestions), less those ignored on this visit
  // (R.shownOverlaps). Reads `dups`.
  function liveSuggestions() { return R.shownOverlaps(R.liveSuggestions(cur, dups), overlapsIgnored); }

  // The suggestion on screen: the one about the selected box, else the strongest.
  function shownSuggestion() {
    return suggestions.filter(function (g) { return g.a === selected || g.b === selected; })[0] || suggestions[0] || null;
  }

  // The box to open a suggestion on: the one it would drop, else its first.
  function suggestionBox(g) { return g.drop >= 0 ? g.drop : g.a; }

  // 'drop', 'keep' or '' for box `i` under the suggestion on screen.
  function suggestionRole(i) {
    var g = shownSuggestion();
    if (!g) return '';
    if (i === g.drop) return 'drop';
    return i === g.a || i === g.b ? 'keep' : '';
  }

  // {suggest-yes}: the suggestion on screen. A drop rejects the box as a duplicate and keeps the
  // other through the save; two objects keeps both (the save then records `overlaps_checked`). One
  // undo step.
  // The rule is R.acceptOverlap.
  function acceptOverlap() {
    if (!cur) return;
    dups = dupGroups();
    suggestions = liveSuggestions();
    var g = shownSuggestion();
    if (!g) { say('No overlap suggestion on this frame.'); return; }
    snapshot();
    R.acceptOverlap(cur.labels, g);
    var text = g.drop >= 0
      ? 'Box ' + (g.drop + 1) + ' rejected as a duplicate of box ' + (g.keep + 1) + ' ({undo} undoes).'
      : 'Boxes ' + (g.a + 1) + ' and ' + (g.b + 1) + ' kept as two objects ({undo} undoes).';
    dups = dupGroups();
    suggestions = liveSuggestions();
    // After the last one, a dataset check suggestion of the frame comes up (if any).
    refineCur = suggestions.length ? null : currentRefine();
    if (refineCur) focusRefine();
    else {
      var next = suggestions.length ? suggestionBox(suggestions[0]) : nextUndecided(-1);
      select(next >= 0 ? next : (g.drop >= 0 ? g.keep : g.a), true);
    }
    say(text + (suggestions.length ? ' ' + suggestions.length + ' more suggestion(s) on this frame.' : ''));
  }

  // {suggest-no} on the suggestion on screen: ignored, as doing anything else always did
  // (R.ignoreOverlap). The file keeps it unanswered (a save sends it as served); only this visit
  // stops showing it, so the next one (or the dataset check's) comes up. No undo step: nothing
  // changed.
  function ignoreOverlap() {
    if (!cur) return;
    dups = dupGroups();
    suggestions = liveSuggestions();
    var g = shownSuggestion();
    if (!g) return;
    overlapsIgnored = R.ignoreOverlap(overlapsIgnored, g);
    suggestions = liveSuggestions();
    refineCur = suggestions.length ? null : currentRefine();
    if (refineCur) focusRefine();
    else if (suggestions.length) select(suggestionBox(suggestions[0]), true);
    else refresh();
    say('Overlap suggestion ignored on this visit: nothing changed on the frame.' +
      (suggestions.length ? ' ' + suggestions.length + ' more suggestion(s) on this frame.' : ''));
  }

  // The card's block for the suggestion on screen: a one-line head (what is suggested, how many),
  // its answer (in the bar at the screen's foot while it shows: `inBar`), then why and the warnings,
  // which may take any height under the answer.
  function suggestionText(g) {
    return g.drop >= 0 ? 'Drop box ' + (g.drop + 1) + ', keep box ' + (g.keep + 1) + '?'
      : 'Two objects: keep boxes ' + (g.a + 1) + ' and ' + (g.b + 1) + '?';
  }
  function suggestionBlock(inBar) {
    var g = shownSuggestion();
    if (!g) return null;
    var s = g.s, box = el('div', 'rv-q-sug');
    box.appendChild(sugHead(g.drop >= 0
      ? 'Suggested: drop box ' + (g.drop + 1) + ', keep box ' + (g.keep + 1) + '.'
      : 'Suggested: two objects, keep boxes ' + (g.a + 1) + ' and ' + (g.b + 1) + '.',
      suggestions.length > 1 ? (suggestions.indexOf(g) + 1) + ' of ' + suggestions.length : ''));
    var yes = decideButton(g.drop >= 0 ? 'Accept: drop box ' + (g.drop + 1) : 'Accept: keep both', 'suggest-yes', 'ok', acceptOverlap);
    if (inBar) barBtns.appendChild(yes);
    else {
      var row = el('div', 'rv-q-btns rv-q-sug-btns');
      row.appendChild(yes);
      box.appendChild(row);
    }
    // The whole suggestion when its line cuts it (a phone shows no title).
    box.appendChild(el('div', 'rv-q-sug-full', box.firstChild.title));
    if (s.why) box.appendChild(el('div', 'muted', s.why + '.'));
    if (s.low_confidence) box.appendChild(el('div', 'chip warn', 'Lower confidence: the closer look gave no answer, only the detectors count.'));
    if (s.weak) {
      box.appendChild(el('div', 'chip bad', 'Look closely: something (' + fmtScore(s.other_score) +
        ') was seen on the box to drop. 6 of 17 such drops removed a real object.'));
    }
    return box;
  }

  // A suggestion block's first line: the suggestion, cut to one line (the whole of it in the
  // title), and where it is among the frame's (`count`), so the answers under it keep their place.
  function sugHead(text, count) {
    var h = el('div', 'rv-q-sug-head');
    h.appendChild(el('span', 'rv-q-sug-q', text));
    if (count) h.appendChild(el('span', 'rv-q-sug-n muted', count));
    h.title = text;
    return h;
  }

  // ---- the dataset check's suggestions (labels.refine) --------------------------------------
  //
  // One is current at a time (R.refineCurrent): strongest first, and only once no overlap
  // suggestion is on screen (those keep {suggest-yes}). Accept ({suggest-yes}) and No
  // ({suggest-no}) are edits like any other: one undo step, kept in a draft, saved with the frame
  // by the ordinary save. Anything else the reviewer does leaves the suggestion open; an edit that
  // makes it no longer apply (a rejected, moved, too-small or unsure box) ends it by itself
  // (R.liveRefine on the frame as it is now).

  function liveRefine() { return cur ? R.liveRefine(cur.labels, classes, hiddenClasses) : []; }

  // The box of an accepted add the reviewer is still fitting (R.adjustingBox), -1 for none.
  function adjusting() { return cur ? R.adjustingBox(boxes()) : -1; }

  // The current suggestion, worked out again (reads `suggestions`): none while an accepted add's
  // box is being adjusted, so the next one waits for its Accept box.
  function currentRefine() {
    if (adjusting() >= 0) return null;
    return R.refineCurrent(liveRefine(), suggestions.length > 0, refinePutOff);
  }

  // What the frame shows for the current suggestion (R.refineFocus), null for none.
  function refineShown() { return cur && refineCur ? R.refineFocus(refineCur.l, boxes()) : null; }

  // The proposed box of the current add / tighten, as a box the drawing and the overview take.
  function ghostBox() {
    var f = refineShown();
    if (!f || !f.ghost) return null;
    var t = boxes()[f.mark];
    return { bbox: f.ghost, label: refineCur.l.label || (t ? t.label : ''), score: refineCur.l.score, state: 'ghost' };
  }

  // What the view frames: the selected box; the current suggestion's part of the frame when its
  // box is selected (a tighter box: both boxes), or when nothing is selected and it adds a box.
  function viewTarget() {
    var b = boxes()[selected], f = refineShown();
    if (f && f.focus && (f.mark >= 0 ? selected === f.mark : !b)) return { bbox: f.focus };
    return b || null;
  }

  // The current suggestion's kind for box `i` when it is about that box, else ''.
  function refineRole(i) {
    var f = refineShown();
    return f && f.mark >= 0 && f.mark === i ? refineCur.l.kind : '';
  }

  // Bring the current suggestion up: select its box (nothing for an add) and frame it the way a
  // selected box is framed (followTarget).
  function focusRefine() {
    var f = refineShown();
    if (!f) return;
    // A new suggestion on the box already selected frames its own focus (the box and a ghost).
    if (f.mark >= 0) { select(f.mark, true, false); return; }
    selected = -1;
    hoverEdge = null;
    if (f.focus) followTarget({ bbox: f.focus }, false);
    refresh();
    revealSelected(true);
  }

  // Whether the current suggestion is the one in view (its box selected, or for an add none).
  function refineInView() {
    var f = refineShown();
    return !!f && (f.mark >= 0 ? selected === f.mark : selected < 0);
  }

  // What `action` ('suggest-yes' / 'suggest-no') acts on now (R.suggestionKey); a held key is
  // K.resolve's ('held').
  function suggestionRoute(action) {
    if (!cur) return R.suggestionKey(action, false, null, false);
    dups = dupGroups();
    suggestions = liveSuggestions();
    return R.suggestionKey(action, suggestions.length > 0, currentRefine(), false, adjusting() >= 0);
  }

  // {suggest-yes} (yes) / {suggest-no} (no) on the current suggestion, one undo step
  // (R.answerRefine). An accepted add leaves its new box selected and in view to move or resize:
  // the next suggestion waits for {suggest-yes} again (Accept box, finishAdjust). Any other answer
  // brings the next suggestion up, selected and brought into view; after the last, the next box to
  // look at.
  function answerRefine(yes) {
    if (!cur) return;
    dups = dupGroups();
    suggestions = liveSuggestions();
    var c = currentRefine();
    if (!c) { say('No dataset check suggestion on this frame.'); return; }
    var l = c.l, card = R.refineCard(l, boxes(), noHover.matches, K.fill);
    var was = dirty;
    snapshot();
    var r = R.answerRefine(cur.labels, l, yes, classes, hiddenClasses);
    if (!r.ok) {
      undo.pop();
      dirty = was;
      refresh();
      say('That suggestion no longer applies.');
      return;
    }
    lastNudge = null;
    dups = dupGroups();
    suggestions = liveSuggestions();
    refineCur = currentRefine();
    if (adjusting() >= 0) {
      select(adjusting(), true);
      // Handles where handleAt takes them (touchUi), the edges with a mouse; no keys without hover.
      say((card ? card.said_yes : 'Added') + ': drag it or its ' + (touchUi.matches ? 'handles' : 'edges') +
        ' to fit, then ' + (noHover.matches ? 'Accept box.' : '{suggest-yes} (Accept box).') + ' {undo} undoes.');
      return;
    }
    if (refineCur) focusRefine();
    else {
      refineDoneOn = cur.frame;
      var next = nextUndecided(-1);
      select(next >= 0 ? next : r.box, true);
    }
    var text = (card ? (yes ? card.said_yes : card.said_no) : 'Answered') + ' ({undo} undoes).';
    say(text + refineLeft());
  }

  // What the status line adds about the suggestions left on the frame.
  function refineLeft() {
    return refineCur ? ' ' + refineCur.n + ' more suggestion(s) on this frame.' : ' No suggestion left on this frame: ' + saveSays(noHover.matches);
  }

  // {suggest-yes} (Accept box) on an accepted add's box: the adjusting is done (R.endAdjust; no
  // undo step, the edits were theirs) and the next suggestion comes up, else the box stays
  // selected.
  function finishAdjust() {
    if (!cur) return;
    endDrag();
    var at = adjusting();
    R.endAdjust(boxes());
    lastNudge = null;
    dups = dupGroups();
    suggestions = liveSuggestions();
    refineCur = currentRefine();
    if (refineCur) focusRefine();
    else { refineDoneOn = cur.frame; refresh(); }
    say((at >= 0 ? 'Box ' + (at + 1) + ' accepted.' : 'Accepted.') + refineLeft());
  }

  // The card while an accepted add's box is being adjusted: what to do, and Accept box
  // ({suggest-yes}), which brings the next suggestion.
  function adjustBlock(inBar) {
    var at = adjusting(), b = boxes()[at];
    if (!b) return null;
    var box = el('div', 'rv-q-sug rv-q-refine');
    var rest = R.refineCurrent(liveRefine(), suggestions.length > 0, refinePutOff);
    box.appendChild(sugHead('Fit the new ' + b.label + ' box (box ' + (at + 1) + ')', rest ? rest.n + ' left' : ''));
    // The answers right under the head line (their place does not depend on the text under them).
    var row = el('div', 'rv-q-btns rv-q-sug-btns');
    var answers = inBar ? barBtns : row;
    answers.appendChild(decideButton('Accept box', 'suggest-yes', 'ok', finishAdjust));
    if (selected !== at) {
      var show = decideButton('Show it', null, 'secondary', function () { select(at, true); });
      show.title = 'Select the new box and bring it into view';
      row.appendChild(show);
    }
    if (row.childNodes.length) box.appendChild(row);
    box.appendChild(el('div', 'muted', K.fill('Drag it or its ' + (touchUi.matches ? 'handles' : 'edges') + ' to fit the object, then Accept box' + (noHover.matches ? '' : ' ({suggest-yes})') +
      (rest ? ': the next suggestion follows (' + rest.n + ' left).' : ': no suggestion left on this frame.') + ' {undo} undoes.')));
    if (!rest) box.appendChild(el('div', 'muted', REFINE_MISSES));
    return box;
  }

  // In the card's place once the reviewer answered the last suggestion of this frame (none while
  // another is current or a box is being fitted): what is left is not known to be complete.
  function refineDoneBlock() {
    if (!cur || refineDoneOn !== cur.frame || refineCur || adjusting() >= 0) return null;
    var box = el('div', 'rv-q-sug rv-q-refine');
    box.appendChild(el('div', 'muted', 'Dataset check: no suggestion left on this frame.'));
    box.appendChild(el('div', 'muted', REFINE_MISSES));
    return box;
  }

  // Later: the next suggestion of this frame, this one stays open (after the last: the first).
  function putOffRefine() {
    if (!cur) return;
    refinePutOff = R.refineLater(liveRefine(), suggestions.length > 0, refinePutOff);
    refineCur = currentRefine();
    focusRefine();
  }

  // The card of the current suggestion: what is suggested, why, the score, its place, the
  // answers (in the bar at the screen's foot while it shows, else here).
  function refineBlock(inBar) {
    if (adjusting() >= 0) return adjustBlock(inBar);
    if (!refineCur) return null;
    var l = refineCur.l, card = R.refineCard(l, boxes(), noHover.matches, K.fill);
    if (!card) return null;
    var box = el('div', 'rv-q-sug rv-q-refine');
    // One line (the question, cut; whole in the title), the answers, then the evidence, which may
    // take any height: the answers keep their place from one suggestion to the next.
    box.appendChild(sugHead(card.head, refineCur.k + ' of ' + refineCur.n));
    var row = el('div', 'rv-q-btns rv-q-sug-btns');
    var answers = inBar ? barBtns : row;
    var yesB = decideButton(card.yes, 'suggest-yes', 'ok', function () { answerRefine(true); });
    var noB = decideButton(card.no, 'suggest-no', card.no_bad ? 'bad' : 'secondary', function () { answerRefine(false); });
    // Their cells may cut a long answer: the whole of it in the title.
    yesB.title = card.yes; noB.title = card.no;
    answers.appendChild(yesB);
    answers.appendChild(noB);
    if (!refineInView()) {
      var show = decideButton('Show it', null, 'secondary', focusRefine);
      show.title = 'Select the box this suggestion is about and bring it into view';
      row.appendChild(show);
    }
    if (refineCur.n > 1) {
      var later = decideButton('Later', null, 'secondary', putOffRefine);
      later.title = 'The next suggestion of this frame; this one stays open';
      row.appendChild(later);
    }
    if (row.childNodes.length) box.appendChild(row);
    // The whole question when its line cuts it (a phone shows no title).
    box.appendChild(el('div', 'rv-q-sug-full', card.head));
    if (l.why) box.appendChild(el('div', 'muted', l.why));
    box.appendChild(el('div', 'muted', ['Dataset check', card.score, refineCur.k + ' of ' + refineCur.n + ' on this frame']
      .filter(Boolean).join(' · ')));
    if (card.note) box.appendChild(el('div', 'rv-q-refine-note', card.note));
    return box;
  }

  // A frame with unsaved edits asks before it is left.
  function leaveOk() {
    if (!cur || !dirty) return true;
    return window.confirm('Discard ' + (undo.length || 1) + ' unsaved change(s) on this frame?');
  }

  // ---- view-only image adjustment -------------------------------------------------------------

  // The image mode, Brightness and Contrast, the adjusted frame (review-view.js).
  var imageView = window.ReviewView.init({
    $: $, say: say, draw: draw, queueDraw: queueDraw, setText: setText, prefJson: prefJson,
    setPrefJson: setPrefJson, current: current, image: function () { return img; }
  });
  var brightIn = imageView.brightIn, contrastIn = imageView.contrastIn, syncSliders = imageView.syncSliders;
  var imgLabel = imageView.imgLabel, cycleImg = imageView.cycleImg, setImgView = imageView.setImgView;
  var stepBrightness = imageView.stepBrightness, stepContrast = imageView.stepContrast;
  var viewSource = imageView.viewSource;

  // Label size (View): the box tags' font size, like the image sliders: drawn at most once per
  // animation frame while it moves, kept and said once let go. Reset image leaves it.
  var tagSizeIn = $('rv-tag-size'), tagSizeOut = $('rv-tag-size-val');
  if (tagSizeIn) {
    tagSizeIn.value = String(tagSize);
    setText(tagSizeOut, tagSize + ' px');
    tagSizeIn.addEventListener('input', function () {
      var v = window.ReviewTouch.tagSize(Number(tagSizeIn.value));
      if (v === tagSize) return;
      tagSize = v;
      setText(tagSizeOut, v + ' px');
      queueDraw();
    });
    tagSizeIn.addEventListener('change', function () {
      setPrefText('tag-size', String(tagSize));
      say('Labels ' + tagSize + ' px' + (tagSize === 12 ? ' (the default).' : ' (12 is the default).'));
    });
  }
  syncSliders();

  // ---- view (zoom / pan) --------------------------------------------------------------------

  // Frame pixels per CSS pixel at zoom 1 (the canvas point of canvasPoint); / view.z: one CSS
  // pixel in frame pixels at the current zoom.
  function cssScale() {
    var r = canvas.getBoundingClientRect();
    return r.width ? FW / r.width : 1;
  }

  function clampView() {
    view.z = clamp(view.z, 1, MAX_ZOOM);
    if (view.z < 1.001) { view.z = 1; view.ox = 0; view.oy = 0; return; }
    view.ox = clamp(view.ox, 0, FW - FW / view.z);
    view.oy = clamp(view.oy, 0, FH - FH / view.z);
  }

  function fit() {
    view.z = 1; view.ox = 0; view.oy = 0; view.follow = false; view.custom = false;
    quarter = -1;
    draw();
  }

  // ---- "Anything missing?" in quarters ({quarter}, the question's Look in quarters button) ---
  // Missed objects are mostly small or distant, and the question shows the whole frame: each step
  // zooms to the next quarter (ReviewTouch.quarterView: top left, top right, bottom left, bottom
  // right, each QUARTER_SHARE of the frame's sides), the fifth back to the whole frame. Following
  // the selection is off during the look (a drawn box is not zoomed to) and comes back after it,
  // without touching the saved preference. Only while the question is open on this frame.
  function quarterOpen() { return !!cur && missingAsked === cur.frame; }

  function lookQuarter() {
    if (!quarterOpen()) return false;
    // The look is on the frame: the work area back where a frame lands (revealFrame's place) when
    // the page was scrolled away from it (to the panel, under the frame).
    if (Math.abs(window.pageYOffset - fitScroll) > 1) { releaseFrame(); window.scrollTo(window.pageXOffset, fitScroll); }
    if (quarter < 0) quarterFollow = view.follow;
    var next = quarter + 1;
    if (next > 3) { endQuarters(); return true; }
    var r = window.ReviewTouch.quarterView(next, FW, FH, QUARTER_SHARE);
    quarter = next;
    view.follow = false;
    view.custom = false;
    view.z = FW / (r[2] - r[0]);
    view.ox = r[0]; view.oy = r[1];
    clampView();
    refresh();
    sayNote(missingText());
    return true;
  }

  // Back to the whole frame (the fifth {quarter}, Esc, Fit): following as it was before the look.
  function endQuarters() {
    if (quarter < 0) return false;
    quarter = -1;
    view.follow = quarterFollow;
    view.custom = false;
    view.z = 1; view.ox = 0; view.oy = 0;
    refresh();
    if (quarterOpen()) sayNote(missingText());
    return true;
  }

  var QUARTER_NAMES = ['Top left', 'Top right', 'Bottom left', 'Bottom right'];

  // Zoom so the box `b` with a margin fills about 60% of the view, centred on it.
  function zoomTo(b) {
    if (!b) return;
    var W = FW, H = FH;
    var bw = Math.max(MIN_BOX, b.bbox[2] - b.bbox[0]), bh = Math.max(MIN_BOX, b.bbox[3] - b.bbox[1]);
    view.z = clamp(Math.min(W * 0.6 / bw, H * 0.6 / bh), 1, MAX_ZOOM);
    view.ox = (b.bbox[0] + b.bbox[2]) / 2 - W / view.z / 2;
    view.oy = (b.bbox[1] + b.bbox[3]) / 2 - H / view.z / 2;
    clampView();
  }

  // The one Zoom to box / Fit toggle reads Fit (and fits) while following the selection, or when
  // there is no box to zoom to; with a mouse also while zoomed by hand (the wheel, - / +). On the
  // touch UI a pinch-zoomed frame keeps Zoom to box (the box to come back to).
  function zoomBoxFits() { return view.follow || !viewTarget() || (!touchUi.matches && view.z > 1); }

  // Zoom to the selected box and keep following the selection (until Fit; after the wheel or a pan
  // the next box is zoomed to again, followTarget). With a dataset check suggestion on screen, to
  // what viewTarget frames.
  function zoomToSelected() {
    var b = viewTarget();
    if (!b) { say('No box selected: {next-box} selects one.'); return false; }
    quarter = -1;
    view.follow = true;
    view.custom = false;
    zoomTo(b);
    draw();
    return true;
  }

  // The viewer's choice ({zoom-fit}, the Zoom to box / Fit toggle, View's Fit whole frame): kept
  // for the next frames (followPref). The wheel, a pinch or a pan make the view custom: the next
  // box is zoomed to, and that becomes the choice (followTarget).
  function chooseZoom() { if (zoomToSelected()) setFollowPref(true); }
  // During the quarter look Fit ends the look: the whole frame, the preference as it was.
  function chooseFit() {
    if (endQuarters()) return;
    setFollowPref(false); fit();
  }
  // {zoom-fit}, one key for both (K.zoomOrFit): fit while following the selection, after a zoom or
  // pan by hand and during the quarter look; else zoom to the box and follow it.
  function zoomOrFit() {
    if (K.zoomOrFit({ follow: view.follow, custom: view.custom, quarter: quarter >= 0 }) === 'fit') chooseFit();
    else chooseZoom();
  }

  // The view was changed by hand (the wheel, a pinch, a pan, the overview, - / +), after
  // clampView: zoomed, it is custom (followTarget zooms to the next box); back at the whole frame
  // it is not, and the viewer's Fit / Zoom to box choice holds again.
  function byHand() {
    if (view.z > 1) { view.follow = false; view.custom = true; return; }
    if (!view.custom) return;
    view.custom = false;
    if (quarter < 0) view.follow = followPref();
  }

  // Zoom by hand by `factor` keeping the canvas point (cx, cy) on the same frame point.
  function zoomAt(cx, cy, factor) {
    var fx = cx / view.z + view.ox, fy = cy / view.z + view.oy;
    view.z = clamp(view.z * factor, 1, MAX_ZOOM);
    view.ox = fx - cx / view.z;
    view.oy = fy - cy / view.z;
    clampView();
    byHand();
    draw();
  }

  // Zoomed: pan so the box `b` is in view (centred when it is not).
  function panTo(b) {
    if (!b || view.z <= 1) return;
    var vw = FW / view.z, vh = FH / view.z;
    var bb = b.bbox;
    if (bb[0] >= view.ox && bb[2] <= view.ox + vw && bb[1] >= view.oy && bb[3] <= view.oy + vh) return;
    view.ox = (bb[0] + bb[2]) / 2 - vw / 2;
    view.oy = (bb[1] + bb[3]) / 2 - vh / 2;
    clampView();
  }

  // The view for a new selection `vt` (viewTarget) on this frame or a new one
  // (ReviewTouch.nextView): the same box keeps the view (only brought into it); else a custom view
  // (wheel, pinch, pan, overview) zooms to the box and Zoom to box becomes the choice, else the
  // choice holds: Zoom to box or the whole frame. No box: the view stays, but a new frame
  // (`newFrame`, shown whole) after a custom view still makes Zoom to box the choice. The quarter
  // look holds its own view (following is off until it ends).
  function followTarget(vt, sameBox, newFrame) {
    if (!vt) {
      if (newFrame && view.custom) { view.custom = false; view.follow = true; setFollowPref(true); }
      return;
    }
    if (quarter >= 0) { panTo(vt); return; }
    var how = window.ReviewTouch.nextView({ follow: view.follow, custom: view.custom, sameBox: sameBox });
    if (how === 'keep') { panTo(vt); return; }
    if (how === 'box') {
      if (view.custom) { view.custom = false; setFollowPref(true); }
      view.follow = true;
      zoomTo(vt);
      return;
    }
    view.z = 1; view.ox = 0; view.oy = 0;
  }

  // DOM writes that change nothing still dirty the style and layout, and every draw runs these
  // (then reads the layout): each writes only a value that differs.
  function setText(e, t) { if (e && e.textContent !== t) e.textContent = t; }
  function setTitle(e, t) { if (e && e.title !== t) e.title = t; }
  function setHidden(e, h) { if (e && e.hidden !== h) e.hidden = h; }
  function setClass(e, c, on) { if (e && e.classList.contains(c) !== on) e.classList.toggle(c, on); }
  function setAttr(e, k, v) { if (e && e.getAttribute(k) !== v) e.setAttribute(k, v); }

  function updateViewUi() {
    var zoomed = view.z > 1;
    var sb = viewTarget();
    // One toggle (zoomBoxFits): Fit or Zoom to box.
    setHidden(fitBtn, true);
    if (zoomBoxBtn) {
      var fits = zoomBoxFits();
      setText(zoomBoxBtn, fits ? 'Fit' : 'Zoom to box');
      setTitle(zoomBoxBtn, touchUi.matches ? ''
        : K.fill(fits ? 'Show the whole frame ({zoom-fit})' : 'Zoom to the selected box and follow the selection ({zoom-fit})'));
      // Its slot stays: shown and hidden in place.
      setClass(zoomBoxBtn, 'rv-off', !sb && !zoomed);
      // Its text names what a click does; no pressed state (a filled "Fit" reads as the main action).
      if (zoomBoxBtn.hasAttribute('aria-pressed')) zoomBoxBtn.removeAttribute('aria-pressed');
    }
    setText(zoomText, zoomed ? Math.round(view.z * 100) + '%' : '');
    // - and + stay in their slots; at the end of the range they do nothing, so they say so.
    var noOut = !cur || !zoomed, noIn = !cur || view.z >= MAX_ZOOM;
    if (zoomOutBtn && zoomOutBtn.disabled !== noOut) zoomOutBtn.disabled = noOut;
    if (zoomInBtn && zoomInBtn.disabled !== noIn) zoomInBtn.disabled = noIn;
    // The touch UI has the image setting in the View menu (style.css drops its slot there).
    if (imgBtn) {
      setText(imgBtn, imgLabel());
      setTitle(imgBtn, touchUi.matches
        ? 'Image enhancement, view only: cycles auto / off / bright / bright + equalised; View has Brightness, Contrast and Reset image'
        : K.fill('Image enhancement, view only: {image} cycles auto / off / bright / bright + equalised; {darker} and {brighter} brightness, {flatter} and {steeper} contrast (View has the sliders), {image-reset} resets'));
    }
    touchViewUi();
  }

  // ---- drawing ------------------------------------------------------------------------------

  var media = function (q) { return window.matchMedia ? window.matchMedia(q) : { matches: false }; };
  // The one-column page (same width as the stylesheet); small canvas or a finger.
  var oneColumn = media('(max-width: 900px)');
  var touchUi = media('(max-width: 900px), (pointer: coarse)');
  // No hover: the keys and "the pointer over a box" mean nothing, the answers name the buttons.
  var noHover = media('(hover: none)');
  // Whether the frame follows the selected box (Zoom to box) or shows whole (Fit): the viewer's last
  // choice, kept per layout (loadFrame takes it again on each frame). The frame is the editor and
  // the overview shows the whole frame, so both layouts follow by default (`follow` on one column,
  // `follow-wide` on two).
  function followPref() { return oneColumn.matches ? pref('follow', true) : pref('follow-wide', true); }
  function setFollowPref(on) { setPref(oneColumn.matches ? 'follow' : 'follow-wide', on); }
  view.follow = followPref();

  // The box's shorter side as drawn, CSS pixels.
  function boxSideCss(bb) {
    return Math.min(bb[2] - bb[0], bb[3] - bb[1]) * view.z / cssScale();
  }

  // Half size of a touch handle in CSS pixels. It follows the box, so a small box keeps its object
  // in view: a sixth of the shorter side, 2 to 5 px.
  function handleCss(bb) {
    return clamp(boxSideCss(bb) / 6, 2, HANDLE_CSS);
  }

  // A handle's outward direction, across and down: -1, 0 (a side's middle) or 1.
  function handleDx(n) { return n.indexOf('w') >= 0 ? -1 : (n.indexOf('e') >= 0 ? 1 : 0); }
  function handleDy(n) { return n.indexOf('n') >= 0 ? -1 : (n.indexOf('s') >= 0 ? 1 : 0); }

  function handlePoints(bb) {
    var cx = (bb[0] + bb[2]) / 2, cy = (bb[1] + bb[3]) / 2;
    var corners = [['nw', bb[0], bb[1]], ['ne', bb[2], bb[1]], ['se', bb[2], bb[3]], ['sw', bb[0], bb[3]]];
    var shorter = boxSideCss(bb);
    // Small boxes: the side handles go first, a box under 10 CSS px has none (a drag moves it).
    if (shorter < 10) return [];
    if (shorter < 24) return corners;
    return [corners[0], ['n', cx, bb[1]], corners[1], ['e', bb[2], cy],
      corners[2], ['s', cx, bb[3]], corners[3], ['w', bb[0], cy]];
  }

  // The size floor's word for box `b` (R.floorNote on the frame's size as it is now, so a resize
  // or a box being drawn follows), null = nothing to say. Information only.
  function floorOf(b) { return cur ? R.floorNote(b, cur.width, cur.height, sizeFloor) : null; }

  function tagText(b, i) {
    return markOf(b) + (b.difficult ? '?! ' : '') + (i + 1) + ' ' + b.label +
      (b.score != null ? ' ' + fmtScore(b.score) : '') +
      (b.source === 'auto' && b.triage === 'accept' && b.state !== 'rejected' ? ' ✓' : '') +
      (floorOf(b) ? ' · too small' : '');
  }

  // The tag's lead for the box the current dataset check suggestion is about (refineRole).
  function refineTag(kind) {
    if (kind === 'verify') return 'check? ';
    if (kind === 'relabel') return '→ ' + refineCur.l.label + '? ';
    if (kind === 'tighten') return R.tightenWord(refineCur.l, boxes()) === 'tighter' ? 'tighter? ' : 'better box? ';
    return '';
  }

  // Spotlight on: a selected box is the only bright one (veil over the frame, the others dim).
  function spotlit() { return spotlight && !!boxes()[selected]; }

  // ---- the canvas buffer --------------------------------------------------------------------
  // The canvas's CSS size x devicePixelRatio, drawn through the view's transform (draw), so a line
  // of 1 CSS px is one sharp line at any zoom. Its width is the canvas's device pixel width
  // (ResizeObserver's devicePixelContentBoxSize where the browser has it, else the CSS width x
  // devicePixelRatio); its height follows from that width and the frame's ratio, never from the
  // canvas's CSS height, which style.css takes from the buffer's ratio (so no resize loop).
  var BUFFER_MAX = 16e6;   // pixels: under every browser's canvas limit (Safari: 16.7M)
  var devPx = { w: 0, css: 0, dpr: 0 };   // ResizeObserver: the device pixel width at a CSS width
  function syncBuffer(r) {
    if (!r.width) return;   // not shown: the buffer waits
    var dpr = window.devicePixelRatio || 1;
    // The device pixel width the browser reported, when it is of this width and ratio and agrees
    // with them (within the 2 px of its rounding): an emulated ratio (DevTools, headless) reports
    // the screen's own and would leave the buffer at a fraction of its pixels.
    var bw = devPx.w && devPx.dpr === dpr && Math.abs(devPx.css - r.width) < 0.01 && Math.abs(devPx.w - r.width * dpr) <= 2
      ? devPx.w : Math.round(r.width * dpr);
    var bh = Math.round(bw * FH / FW);
    if (bw * bh > BUFFER_MAX) {
      bw = Math.floor(bw * Math.sqrt(BUFFER_MAX / (bw * bh)));
      bh = Math.round(bw * FH / FW);
    }
    bw = Math.max(1, bw); bh = Math.max(1, bh);
    if (canvas.width !== bw) canvas.width = bw;
    if (canvas.height !== bh) canvas.height = bh;
  }

  // What draw() measured for this drawing: device pixels per frame pixel at the zoom (`kx`, `ky`),
  // device pixels per CSS pixel (`dpr`, the buffer's own) and one CSS pixel in frame pixels (`px`).
  var dm = { kx: 1, ky: 1, dpr: 1, px: 1 };

  // A box's tag: `text` on `color` above the box `bb` (frame px; at the view's top below it when
  // there is room, else inside its top: ReviewTouch.tagTop), its left at the box's left, kept in
  // the view. Drawn in the buffer's own pixels at a whole device pixel font size: a font of a
  // fraction of a frame pixel scaled up by the view (a zoomed frame on a large window) measures
  // and draws wider than its size in Chrome, and the text ran out of its tag.
  function drawTag(text, bb, color, vy0, vy1) {
    var top = Math.round((window.ReviewTouch.tagTop(bb, vy0, vy1, tg.th) - view.oy) * dm.ky);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.font = tg.font;
    ctx.textBaseline = 'bottom';
    var tw = Math.ceil(ctx.measureText(text).width) + 2 * tg.pad;
    var tx = clamp(Math.round((bb[0] - view.ox) * dm.kx), 0, Math.max(0, canvas.width - tw));
    ctx.fillStyle = color;
    ctx.fillRect(tx, top, tw, tg.h);
    ctx.fillStyle = '#000000';
    ctx.fillText(text, tx + tg.pad, top + tg.h - Math.round(tg.pad / 2));
    ctx.restore();
  }

  // Frame pixels -> the buffer, through the view.
  function viewTransform() { ctx.setTransform(dm.kx, 0, 0, dm.ky, -view.ox * dm.kx, -view.oy * dm.ky); }

  // A line `w` CSS px wide around the rect [x0, y0, x1, y1] (frame px), `gap` CSS px outside it,
  // on whole device pixels: it starts at the first device pixel edge at or outside the rect's
  // edge, so no line pixel covers a pixel of the box at any zoom (the object's edge stays seen).
  function strokeOut(x0, y0, x1, y1, gap, w) {
    var kx = dm.kx, ky = dm.ky;
    var lw = Math.max(1, Math.round(w * dm.dpr)), o = Math.round(gap * dm.dpr) + lw / 2;
    var l = Math.floor((x0 - view.ox) * kx + 1e-6) - o, t = Math.floor((y0 - view.oy) * ky + 1e-6) - o;
    var r = Math.ceil((x1 - view.ox) * kx - 1e-6) + o, b = Math.ceil((y1 - view.oy) * ky - 1e-6) + o;
    ctx.lineWidth = lw / kx;
    ctx.strokeRect(l / kx + view.ox, t / ky + view.oy, (r - l) / kx, (b - t) / ky);
  }

  // The edges `which` ('n', 'se', ...) of the rect [x0, y0, x1, y1] as bands `w` CSS px wide just
  // outside it, on whole device pixels like strokeOut (the edge a mouse would grab, handleAt).
  function fillEdges(x0, y0, x1, y1, which, w) {
    var kx = dm.kx, ky = dm.ky, ox = view.ox, oy = view.oy;
    var lw = Math.max(1, Math.round(w * dm.dpr));
    var l = Math.floor((x0 - ox) * kx + 1e-6), t = Math.floor((y0 - oy) * ky + 1e-6);
    var r = Math.ceil((x1 - ox) * kx - 1e-6), b = Math.ceil((y1 - oy) * ky - 1e-6);
    if (which.indexOf('n') >= 0) ctx.fillRect((l - lw) / kx + ox, (t - lw) / ky + oy, (r - l + 2 * lw) / kx, lw / ky);
    if (which.indexOf('s') >= 0) ctx.fillRect((l - lw) / kx + ox, b / ky + oy, (r - l + 2 * lw) / kx, lw / ky);
    if (which.indexOf('w') >= 0) ctx.fillRect((l - lw) / kx + ox, (t - lw) / ky + oy, lw / kx, (b - t + 2 * lw) / ky);
    if (which.indexOf('e') >= 0) ctx.fillRect(r / kx + ox, (t - lw) / ky + oy, lw / kx, (b - t + 2 * lw) / ky);
  }

  function draw() {
    var cr = canvas.getBoundingClientRect();
    syncBuffer(cr);
    clampView();
    updateViewUi();
    var z = view.z;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    var cs = cr.width ? FW / cr.width : 1;   // cssScale()
    var px = dm.px = cs / z;
    dm.kx = canvas.width / FW * z;
    dm.ky = canvas.height / FH * z;
    dm.dpr = cr.width ? canvas.width / cr.width : (window.devicePixelRatio || 1);
    viewTransform();
    // Sharp frame pixels once one is 3 CSS px or more on screen: an edge is a clean step to line
    // a box up with, not a blur.
    ctx.imageSmoothingEnabled = z / cs < 3;
    var src = viewSource();
    if (src) ctx.drawImage(src, 0, 0, FW, FH);
    drawOverview();
    if (!cur || hideBoxes) { drawTapMarker(); return; }
    // Tags: `tagSize` CSS px (View's Label size, 12 by default) at any zoom and frame size. On the
    // touch UI they start at the shown frame's width / 70 (a phone's small frame is not covered
    // by them) and grow with the zoom to that size. They are drawn in the buffer's own pixels
    // (drawTag), at a whole device pixel font size.
    var tagCss = tagSize;
    if (touchUi.matches && cr.width) tagCss = clamp(cr.width / 70 * z, Math.min(tagSize, cr.width / 70), tagSize);
    tg.dev = Math.max(1, Math.round(tagCss * dm.dpr));
    tg.pad = Math.round(tg.dev / 3);
    tg.h = tg.dev + tg.pad;
    tg.th = tg.h / dm.ky;
    tg.font = tg.dev + 'px system-ui, sans-serif';
    // The part of the frame in view, top to bottom: tags are placed against it (drawTag keeps
    // them in it across).
    var vy0 = view.oy, vy1 = view.oy + FH / z;
    // Line patterns in frame px (one CSS px = `px`): dashed (rejected, rejected on save), dotted
    // (unsure), the dropped box of an overlap suggestion.
    var DASH = [4 * px, 3 * px], DOT = [px, 1.5 * px], DROP = [3 * px, 2 * px], SOLID = [];
    // The edge of the selected box a mouse would grab (hover), or the one it drags (resize).
    var edgeLit = touchUi.matches ? null : (gesture ? (gesture.mode === 'resize' ? gesture.handle : null) : hoverEdge);
    var spot = spotlit();
    var sb = boxes()[selected];
    if (spot) {
      // The veil, with the selected box cut out.
      ctx.save();
      ctx.fillStyle = 'rgba(0, 0, 0, 0.45)';
      ctx.beginPath();
      ctx.rect(0, 0, FW, FH);
      ctx.rect(sb.bbox[0], sb.bbox[1], sb.bbox[2] - sb.bbox[0], sb.bbox[3] - sb.bbox[1]);
      ctx.fill('evenodd');
      ctx.restore();
    }

    function drawBox(b, i) {
      var l = look(b);
      var bb = b.bbox, x = bb[0], y = bb[1], w = bb[2] - bb[0], h = bb[3] - bb[1];
      var color = COLORS[l] || '#ffffff';
      var dashed = l === 'rejected' || isHint(b);
      var sel = i === selected;
      var role = suggestionRole(i);
      // The box the current dataset check suggestion is about (never while an overlap one shows).
      var rrole = role ? '' : refineRole(i);
      var dim = spot && !sel && !role && !rrole;
      ctx.save();
      var shown = isShown(b);
      var strong = l === 'review' || l === 'likely';
      // Shown dismissed boxes and the unlikely ones sit back: the eye goes to the likely ones.
      var quiet = isDismissed(b) ? 0.85 : (l === 'unlikely' ? 0.6 : 1);
      ctx.globalAlpha = (l === 'rejected' ? 0.7 : 1) * quiet * (shown ? 1 : 0.2) * (dim ? 0.35 : 1);
      // Every line lies outside the box (strokeOut): 1 px in the box's colour. The flagged ones
      // (review, likely) have a 1 px dark line beyond it. The selected box has the dark line and a
      // 1 px white one beyond that: the dark reads on a bright frame, the white on a dark one, and
      // no other box has white, so the selection stands out with Spotlight off too. Nothing is
      // drawn inside a box but a rejected one's cross.
      if (sel) {
        ctx.strokeStyle = '#ffffff';
        strokeOut(bb[0], bb[1], bb[2], bb[3], 0, 3);
      }
      if (sel || strong) {
        ctx.strokeStyle = '#000000';
        strokeOut(bb[0], bb[1], bb[2], bb[3], 0, 2);
      }
      ctx.setLineDash(dashed ? DASH : (b.difficult ? DOT : SOLID));
      ctx.strokeStyle = color;
      strokeOut(bb[0], bb[1], bb[2], bb[3], 0, 1);
      ctx.setLineDash(SOLID);
      if (sel && edgeLit) {
        // The edge a mouse would grab (or drags): all three lines white, 3 px.
        ctx.globalAlpha = 1;
        ctx.fillStyle = '#ffffff';
        fillEdges(bb[0], bb[1], bb[2], bb[3], edgeLit, 3);
      }
      if (role) {
        // The pair of the suggestion on screen, a ring outside the box (and its selection lines):
        // dashed around the box it drops.
        ctx.setLineDash(role === 'drop' ? DROP : SOLID);
        ctx.strokeStyle = role === 'drop' ? COLORS.sugDrop : COLORS.sugKeep;
        strokeOut(bb[0], bb[1], bb[2], bb[3], 4, 1.5);
        ctx.setLineDash(SOLID);
      }
      if (rrole) {
        // A ring outside the box (and its selection lines) in the suggestion's colour: a solid
        // line on a dark one.
        ctx.strokeStyle = '#000000';
        strokeOut(bb[0], bb[1], bb[2], bb[3], 3, 3);
        ctx.strokeStyle = COLORS.ghost;
        strokeOut(bb[0], bb[1], bb[2], bb[3], 4, 1);
      }
      if (l === 'rejected') {
        ctx.setLineDash(dashed ? DASH : SOLID);
        ctx.lineWidth = px;
        ctx.strokeStyle = color;
        ctx.beginPath();
        ctx.moveTo(x, y); ctx.lineTo(x + w, y + h);
        ctx.moveTo(x + w, y); ctx.lineTo(x, y + h);
        ctx.stroke();
        ctx.setLineDash(SOLID);
      }
      // Tags: in full for the selected and the hovered box; none on dimmed boxes; a decided box
      // already checked shows its number only.
      var full = sel || i === hoverIdx;
      var tag = showTags && shown && (full || !dim);
      if (tag) {
        if (full) ctx.globalAlpha = 1;
        var text = (role === 'drop' ? 'drop? ' : (role === 'keep' ? 'keep ' : '')) + refineTag(rrole) +
          ((full || b.state === 'pending' || !b._checked) ? tagText(b, i) : String(i + 1));
        drawTag(text, b.bbox, color, vy0, vy1);
      }
      ctx.restore();
    }

    // The selected box last (on top), the hovered one just before it.
    boxes().forEach(function (b, i) {
      if (!isOff(b) && i !== selected && i !== hoverIdx) drawBox(b, i);
    });
    var hb = boxes()[hoverIdx];
    if (hb && hoverIdx !== selected && !isOff(hb)) drawBox(hb, hoverIdx);
    if (sb && !isOff(sb)) drawBox(sb, selected);
    // The proposed box of the current dataset check suggestion (add, tighten): dashed in its own
    // colour on a dark dash outside it, a light fill, its own tag; no box of the frame looks like it.
    var gb = ghostBox();
    if (gb) {
      var gbb = gb.bbox, gx = gbb[0], gy = gbb[1], gw = gbb[2] - gbb[0], gh = gbb[3] - gbb[1];
      ctx.save();
      ctx.fillStyle = 'rgba(178, 107, 255, 0.16)';
      ctx.fillRect(gx, gy, gw, gh);
      ctx.setLineDash([5 * px, 3 * px]);
      ctx.strokeStyle = '#000000';
      strokeOut(gbb[0], gbb[1], gbb[2], gbb[3], 0, 3);
      ctx.strokeStyle = COLORS.ghost;
      strokeOut(gbb[0], gbb[1], gbb[2], gbb[3], 1, 1);
      ctx.setLineDash(SOLID);
      if (showTags) {
        var gt = (refineCur.l.kind === 'add' ? 'add? ' : 'tighter? ') + gb.label +
          (gb.score != null ? ' ' + fmtScore(gb.score) : '');
        drawTag(gt, gb.bbox, COLORS.ghost, vy0, vy1);
      }
      ctx.restore();
    }
    // Touch: the selected box's handles as small hollow squares just outside its corners and
    // sides (HANDLE_OUT_CSS past the edge), so none sits on its edge; handleAt takes a finger on
    // the square and around it. A mouse grabs the edges themselves: no squares.
    if (sb && touchUi.matches && !(gesture && gesture.mode === 'draw' && gesture.moved)) {
      var hs = handleCss(sb.bbox) * px, ho = HANDLE_OUT_CSS * px + hs;
      ctx.save();
      handlePoints(sb.bbox).forEach(function (p) {
        var hx = p[1] + handleDx(p[0]) * ho;
        var hy = p[2] + handleDy(p[0]) * ho;
        ctx.lineWidth = 3 * px;
        ctx.strokeStyle = '#000000';
        ctx.strokeRect(hx - hs, hy - hs, 2 * hs, 2 * hs);
        ctx.lineWidth = px;
        ctx.strokeStyle = '#ffffff';
        ctx.strokeRect(hx - hs, hy - hs, 2 * hs, 2 * hs);
      });
      ctx.restore();
    }
    if (gesture && gesture.mode === 'draw' && gesture.moved) {
      ctx.save();
      ctx.setLineDash([3 * px, 2 * px]);
      ctx.strokeStyle = COLORS.added;
      var r = norm(gesture);
      strokeOut(r[0], r[1], r[2], r[3], 0, 1);
      ctx.restore();
    }
    drawTapMarker();
  }

  function norm(d) {
    return [Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.max(d.x0, d.x1), Math.max(d.y0, d.y1)];
  }


  // The first corner of a two-tap box (Draw, Redraw): a cross in a ring, the same size on screen
  // at any zoom (draw's transform and units).
  function drawTapMarker() {
    if (!taps || !taps.first) return;
    var k = dm.px, p = taps.first, r = 9 * k;
    ctx.save();
    viewTransform();
    ctx.lineWidth = 3 * k;
    ctx.strokeStyle = '#000000';
    ctx.beginPath();
    ctx.arc(p[0], p[1], r, 0, 2 * Math.PI);
    ctx.moveTo(p[0] - 2 * r, p[1]); ctx.lineTo(p[0] + 2 * r, p[1]);
    ctx.moveTo(p[0], p[1] - 2 * r); ctx.lineTo(p[0], p[1] + 2 * r);
    ctx.stroke();
    ctx.lineWidth = 1.5 * k;
    ctx.strokeStyle = taps.kind === 'redraw' ? '#ffffff' : COLORS.added;
    ctx.stroke();
    ctx.restore();
  }

  // The overview (one column: over the frame while it is zoomed or follows the selection; two
  // columns: with every frame, at the top of the side panel or in a corner of the frame,
  // placeLayout): the whole frame at the overview's CSS size (x devicePixelRatio), every shown box
  // as a thin outline, the selected one on a dark line, and a veil outside the part the frame
  // shows. Held while a gesture runs: the frame would move under the fingers of a pinch that
  // crossed zoom 1.
  var overviewCache = null;   // {img, src, key (viewGen), w, h, canvas}: the frame at the overview's size

  // The frame's rect in the overview's box, CSS px, or null while it is not laid out: inside its
  // border (the corner layout has one), and centred when the box is wider or taller than the
  // frame (style.css caps its height in the side panel, `object-fit: contain`).
  function ovFrameRect() {
    var r = overview.getBoundingClientRect();
    var bl = overview.clientLeft || 0, bt = overview.clientTop || 0;
    var bw = r.width - 2 * bl, bh = r.height - 2 * bt;
    if (!(bw > 0) || !(bh > 0)) return null;
    var w = Math.min(bw, bh * FW / FH), h = w * FH / FW;
    return { left: r.left + bl + (bw - w) / 2, top: r.top + bt + (bh - h) / 2, width: w, height: h };
  }

  // The frame point under the pointer event `ev` on the overview (frame rect `fr`).
  function ovPoint(ev, fr) {
    return [(ev.clientX - fr.left) * FW / fr.width, (ev.clientY - fr.top) * FH / fr.height];
  }

  // Corner layout: the overview lies over the frame, so it takes the corner that leaves the
  // selected box, its grab band and tag (and a proposed or half-drawn box) in sight
  // (ReviewTouch.overviewCorner; it stays put while its corner covers none of them). style.css
  // places it top right until this runs; the side panel's slot and one column keep it in the flow.
  // It holds its corner while the pointer is over it or drags its rect: it must not jump away from
  // the mouse (its pointerleave and the drag's end take the choice up again).
  var ovCorner = 'tr';
  var OV_INSET = 8;   // CSS px from the frame's edges (style.css: 0.5rem)
  var overOverview = false;   // the pointer is over the overview
  function placeOverview() {
    var st = overview.style;
    // Its containing block: the frame box (style.css).
    var holder = frameBox;
    if (oneColumn.matches || !holder || (ovSlot && ovSlot.contains(overview))) {
      if (st.left || st.top) { st.left = ''; st.top = ''; st.right = ''; }
      return;
    }
    var cr = canvas.getBoundingClientRect(), sr = holder.getBoundingClientRect();
    var or = overview.getBoundingClientRect();
    if (!cr.width || !cr.height || !or.width) return;
    // Frame point -> CSS px in the shown frame.
    var k = view.z * cr.width / FW;
    function css(bb, side, top) {
      return [(bb[0] - view.ox) * k - side, (bb[1] - view.oy) * k - top,
        (bb[2] - view.ox) * k + side, (bb[3] - view.oy) * k + side];
    }
    var keep = [], others = [];
    // The grab band of the selected box's edges (and its lines) on every side, room for a tag above.
    var margin = GRAB_CSS + 3;
    if (cur && !hideBoxes) {
      var sb = boxes()[selected];
      if (sb && !isOff(sb)) keep.push(css(sb.bbox, margin, 20));
      var og = ghostBox();
      if (og) keep.push(css(og.bbox, margin, 20));
      boxes().forEach(function (b, i) { if (i !== selected && isShown(b)) others.push(css(b.bbox, 0, 0)); });
    }
    if (gesture && gesture.mode === 'draw' && gesture.moved) keep.push(css(norm(gesture), margin, 20));
    if (!overOverview && !(ovDrag && ovDrag.captured)) ovCorner = window.ReviewTouch.overviewCorner(ovCorner, [cr.width, cr.height], [or.width, or.height], OV_INSET, keep, others);
    var at = window.ReviewTouch.cornerRect(ovCorner, [cr.width, cr.height], [or.width, or.height], OV_INSET);
    // Relative to the frame box's padding box (it is the overview's containing block).
    var left = Math.round(cr.left - sr.left - holder.clientLeft + at[0]) + 'px';
    var top = Math.round(cr.top - sr.top - holder.clientTop + at[1]) + 'px';
    if (st.left !== left) st.left = left;
    if (st.top !== top) st.top = top;
    if (st.right !== 'auto') st.right = 'auto';
  }

  function drawOverview() {
    if (!overview) return;
    // One column: only when asked for ({overview}, View: the frame comes first), and then
    // following keeps it shown when a box too big to zoom on comes up (zoom 1): the frame and the
    // answers under it stay where they were from one decision to the next; before the first frame
    // it shows already when it will be (following), so the frame does not move down under it when
    // the frame comes. Two columns: with every frame, in both layouts.
    var show = oneColumn.matches ? !!(ovNarrow && (cur || !noneShown) && (view.z > 1 || view.follow)) : !!cur;
    if (gesture) show = !overview.hidden;
    if (overview.hidden === show) overview.hidden = !show;
    if (!show) return;
    placeOverview();
    var W = FW, H = FH;
    var dpr = window.devicePixelRatio || 1;
    var fr = ovFrameRect();
    var cssW = fr ? fr.width : (overview.clientWidth || 300);
    var pw = Math.max(1, Math.round(cssW * dpr)), ph = Math.max(1, Math.round(pw * H / W));
    if (overview.width !== pw) overview.width = pw;
    if (overview.height !== ph) overview.height = ph;
    var c = overview.getContext('2d');
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, pw, ph);
    var src = viewSource();
    if (src) {
      // Scaled down once per frame, setting and size (a pinch redraws this on every move): the
      // adjusted frame's canvas stays the same object, so its repaint count tells a new setting.
      var vkey = src === img ? 0 : imageView.viewGen();
      var oc0 = overviewCache;
      if (!oc0 || oc0.img !== img || oc0.src !== src || oc0.key !== vkey || oc0.w !== pw || oc0.h !== ph) {
        var oc = (overviewCache && overviewCache.canvas) || document.createElement('canvas');
        oc.width = pw; oc.height = ph;
        var occ = oc.getContext('2d');
        occ.imageSmoothingEnabled = true;
        occ.imageSmoothingQuality = 'high';
        occ.drawImage(src, 0, 0, pw, ph);
        overviewCache = { img: img, src: src, key: vkey, w: pw, h: ph, canvas: oc };
      }
      c.drawImage(overviewCache.canvas, 0, 0);
    }
    var k = pw / W;
    var sb = boxes()[selected];
    if (!hideBoxes) {
      boxes().forEach(function (b, i) {
        if (i === selected || !isShown(b)) return;
        c.lineWidth = 1.25 * dpr;
        c.strokeStyle = COLORS[look(b)] || '#ffffff';
        c.strokeRect(b.bbox[0] * k, b.bbox[1] * k, (b.bbox[2] - b.bbox[0]) * k, (b.bbox[3] - b.bbox[1]) * k);
      });
      if (sb && !isOff(sb)) {
        // Small here: its colour on a dark line, edge precision is the frame's.
        var r = [sb.bbox[0] * k, sb.bbox[1] * k, (sb.bbox[2] - sb.bbox[0]) * k, (sb.bbox[3] - sb.bbox[1]) * k];
        c.lineWidth = 3 * dpr;
        c.strokeStyle = '#000000';
        c.strokeRect(r[0], r[1], r[2], r[3]);
        c.lineWidth = 1.5 * dpr;
        c.strokeStyle = COLORS[look(sb)] || '#ffffff';
        c.strokeRect(r[0], r[1], r[2], r[3]);
      }
      var og = ghostBox();
      if (og) {
        c.lineWidth = 2 * dpr;
        c.setLineDash([4 * dpr, 2 * dpr]);
        c.strokeStyle = COLORS.ghost;
        c.strokeRect(og.bbox[0] * k, og.bbox[1] * k, (og.bbox[2] - og.bbox[0]) * k, (og.bbox[3] - og.bbox[1]) * k);
        c.setLineDash([]);
      }
    }
    // The veil outside the part in view, and its outline.
    var vx = view.ox * k, vy = view.oy * k, vw = W / view.z * k, vh = H / view.z * k;
    c.fillStyle = 'rgba(0, 0, 0, 0.45)';
    c.beginPath();
    c.rect(0, 0, pw, ph);
    c.rect(vx, vy, vw, vh);
    c.fill('evenodd');
    c.lineWidth = 1.5 * dpr;
    c.strokeStyle = '#ffffff';
    c.strokeRect(vx, vy, vw, vh);
  }

  // The wheel's zoom factor (lines and pages as pixels).
  function wheelFactor(ev) {
    var dy = ev.deltaY * (ev.deltaMode === 1 ? 16 : (ev.deltaMode === 2 ? 400 : 1));
    return Math.exp(-dy * 0.0015);
  }

  // The overview's pointer. A tap selects the smallest shown box there (ReviewTouch.pickBox), else
  // moves the frame's view to centre on that point at the same zoom. A mouse or a pen drags the
  // view's rect while zoomed (ReviewTouch.overviewPan): from inside it, as it is; from outside it,
  // once past TAP_CSS the rect jumps there (centred on the pointer) and the drag goes on. A
  // finger's drag stays the page's (a scroll on one column). The wheel zooms the frame there.
  var ovDrag = null;   // the primary pointer down on the overview: {id, x, y, ox, oy, inside, moving, captured}
  function endOvDrag() {
    var d = ovDrag;
    ovDrag = null;
    if (!d || !d.captured) return;
    try { if (overview.hasPointerCapture(d.id)) overview.releasePointerCapture(d.id); } catch (e) { /* already gone */ }
    // The corner held for the drag is chosen again once the pointer is off the overview.
    if (!overOverview && !overview.hidden) placeOverview();
  }
  overview.addEventListener('pointerenter', function () { overOverview = true; });
  overview.addEventListener('pointerleave', function () {
    overOverview = false;
    // A press that is no drag ends here: a tap is let go on the overview.
    if (ovDrag && !ovDrag.captured) ovDrag = null;
    if (!ovDrag && !overview.hidden) placeOverview();
  });
  overview.addEventListener('pointerdown', function (ev) {
    endOvDrag();
    if (ev.button !== 0) return;
    var d = { id: ev.pointerId, x: ev.clientX, y: ev.clientY, ox: view.ox, oy: view.oy, inside: false, moving: false, captured: false };
    var fr = cur && view.z > 1 && ev.pointerType !== 'touch' ? ovFrameRect() : null;
    if (fr) {
      var p = ovPoint(ev, fr);
      d.inside = p[0] >= view.ox && p[0] <= view.ox + FW / view.z && p[1] >= view.oy && p[1] <= view.oy + FH / view.z;
      try { overview.setPointerCapture(ev.pointerId); d.captured = true; } catch (e) { /* a tap only */ }
      // No text selection or image drag while the rect is dragged.
      ev.preventDefault();
    }
    ovDrag = d;
  });
  overview.addEventListener('pointermove', function (ev) {
    var d = ovDrag;
    if (!d || !d.captured || d.id !== ev.pointerId || !cur) return;
    var fr = ovFrameRect();
    if (!fr) return;
    if (!d.moving) {
      // From inside the rect a mouse's small move already drags it; from outside a tap is kept.
      var still = d.inside ? CLICK_CSS : TAP_CSS;
      if (Math.abs(ev.clientX - d.x) <= still && Math.abs(ev.clientY - d.y) <= still) return;
      d.moving = true;
      if (!d.inside) {
        var p = ovPoint(ev, fr);
        d.ox = p[0] - FW / view.z / 2; d.oy = p[1] - FH / view.z / 2;
        d.x = ev.clientX; d.y = ev.clientY;
      }
    }
    var v = window.ReviewTouch.overviewPan({ z: view.z, ox: d.ox, oy: d.oy }, [FW, FH],
      [(ev.clientX - d.x) * FW / fr.width, (ev.clientY - d.y) * FH / fr.height]);
    view.ox = v.ox; view.oy = v.oy;
    byHand();
    draw();
  });
  overview.addEventListener('pointerup', function (ev) {
    var d = ovDrag;
    if (!d || d.id !== ev.pointerId) return;
    endOvDrag();
    if (d.moving || !cur || overview.hidden) return;
    if (Math.abs(ev.clientX - d.x) > TAP_CSS || Math.abs(ev.clientY - d.y) > TAP_CSS) return;
    var fr = ovFrameRect();
    if (!fr) return;
    var p = ovPoint(ev, fr), x = p[0], y = p[1];
    var idx = [], rects = [];
    if (!hideBoxes) {
      boxes().forEach(function (b, i) { if (isShown(b)) { idx.push(i); rects.push(b.bbox); } });
    }
    // A finger on a small overview: a few CSS px of slack around each box.
    var hit = window.ReviewTouch.pickBox(rects, x, y, 6 * FW / fr.width);
    if (hit >= 0) { select(idx[hit], false); return; }
    // Unzoomed there is nothing to move to, and ending the follow would fold the overview away.
    if (view.z <= 1) return;
    view.ox = x - FW / view.z / 2;
    view.oy = y - FH / view.z / 2;
    clampView();
    byHand();
    draw();
  });
  overview.addEventListener('pointercancel', function (ev) { if (ovDrag && ovDrag.id === ev.pointerId) endOvDrag(); });
  overview.addEventListener('lostpointercapture', function (ev) { if (ovDrag && ovDrag.id === ev.pointerId) endOvDrag(); });
  overview.addEventListener('wheel', function (ev) {
    // The overview's wheel is the frame's zoom, never the page's scroll.
    ev.preventDefault();
    if (!cur || overview.hidden) return;
    var factor = wheelFactor(ev);
    if (factor === 1 || (view.z <= 1 && factor < 1)) return;
    var fr = ovFrameRect();
    if (!fr) return;
    var p = ovPoint(ev, fr), vw = FW / view.z, vh = FH / view.z;
    // About that point: a point outside the part in view is brought to its middle first.
    if (!(p[0] >= view.ox && p[0] <= view.ox + vw && p[1] >= view.oy && p[1] <= view.oy + vh)) {
      view.ox = p[0] - vw / 2; view.oy = p[1] - vh / 2;
      clampView();
    }
    zoomAt((p[0] - view.ox) * view.z, (p[1] - view.oy) * view.z, factor);
  }, { passive: false });

  // ---- side panel ---------------------------------------------------------------------------

  // `cls`: extra classes (`ok` / `bad` colour the decisions).
  function button(text, onClick, cls) {
    var b = el('button', 'small' + (cls ? ' ' + cls : ''), text);
    b.type = 'button';
    b.addEventListener('click', function (ev) { ev.stopPropagation(); onClick(); });
    return b;
  }

  // A chip that opens its glossary sentence (PrismTip, glossary.js `key`): a tap pins it, since
  // touch has no hover. `at` names its place (`box3`, `card3`): an open bubble follows the chip
  // when the panel is drawn again (PrismTip.refresh, renderDecision). Only the selected box's
  // entry and the card have them: a row's chips are plain, so a tap on a row selects its box.
  // tests/it/js_glossary.rs checks every key named here (a literal, the third argument) is in the
  // glossary.
  function termChip(tone, text, key, at) {
    var c = el('button', 'term chip' + (tone ? ' ' + tone : ''), text);
    c.type = 'button';
    c.setAttribute('data-term', key);
    c.setAttribute('data-tip-id', at + ':' + key);
    return c;
  }

  function stateChip(b, at) {
    if (b.state === 'pending') {
      var r = resolved(b);
      if (mustDecide(b)) return termChip('warn', 'needs a decision', 'decide', at);
      return r === 'rejected' ? termChip('bad', 'pending → rejected on save', 'to_reject', at)
        : termChip('', 'pending → accepted on save', 'to_accept', at);
    }
    if (b.state === 'added') return el('span', 'chip drawn', 'drawn');
    return el('span', 'chip ' + (b.state === 'accepted' ? 'ok' : 'bad'), b.state);
  }

  // The auto-labelers' sorting: accept, or review (its reason is on the card's "why" line).
  function triageChip(b, at) {
    if (b.triage === 'accept') return termChip('ok', 'auto: accept', 'auto_accept', at);
    if (b.triage === 'review') return termChip('warn', 'auto: review', 'auto_review', at);
    return null;
  }

  // One muted line: labelers, VLM, SigLIP, the model's score / origin / reason, relabel, moved.
  // What found the box and what checked it. `lineScore`: a score already on screen beside this
  // text (the one-column card's line); a lone labeler with that score is named without it.
  function evidence(b, lineScore) {
    var parts = [];
    var names = Object.keys(b.labelers || {});
    if (names.length) {
      parts.push(names.map(function (k) {
        var s = fmtScore(b.labelers[k]);
        return lineScore && names.length === 1 && s === lineScore ? k : k + ' ' + s;
      }).join(', ') +
        (b.agree === false && names.length < 2 ? ' (one labeler)' : ''));
    } else if (b.agree === false) parts.push('one labeler');
    if (b.vlm) {
      // `expected: yes`: the yes/no question. Older label files hold a one-word answer.
      if (b.vlm.expected === 'yes') parts.push((b.vlm.model || 'VLM') + (b.vlm.ok ? ': yes' : ' sees no ' + b.label));
      else parts.push((b.vlm.model || 'VLM') + ': ' + (b.vlm.answer || 'nothing') +
        (b.vlm.ok ? '' : (b.vlm.expected ? ' (expected ' + b.vlm.expected + ')' : ' (!)')));
    }
    if (b.species_scores) {
      var best = null;
      Object.keys(b.species_scores).forEach(function (k) { if (!best || b.species_scores[k] > b.species_scores[best]) best = k; });
      if (best) parts.push('SigLIP ' + best + ' ' + fmtScore(b.species_scores[best]));
    }
    if (b.source === 'model') {
      // "model prediction 0.67": what found it, then its score (unless the line shows it).
      var m = ['model'];
      if (b.origin) m.push(b.origin.replace(/_/g, ' '));
      if (b.score != null && !names.length && fmtScore(b.score) !== lineScore) m.push(fmtScore(b.score));
      if (b.reason) m.push(b.reason);
      parts.push(m.join(' '));
    } else if (isDismissed(b)) parts.push(hiddenWhy(b));
    else if (b.reason) parts.push(b.reason);
    if (b.model_label && b.model_label !== b.label) parts.push('was ' + b.model_label);
    if (b.orig_bbox) parts.push('moved');
    return parts.join(' · ');
  }

  function classSelect(b, i) {
    var sel = document.createElement('select');
    sel.className = 'bx-label';
    sel.setAttribute('aria-label', 'Class of box ' + (i + 1));
    var names = visible();
    if (names.indexOf(b.label) < 0) names.unshift(b.label);
    names.forEach(function (c) {
      var o = el('option', null, c + (classes.indexOf(c) < 0 ? ' (not a class)' : (isHiddenClass(c) ? ' (hidden)' : '')));
      o.value = c;
      if (c === b.label) o.selected = true;
      sel.appendChild(o);
    });
    sel.addEventListener('click', function (ev) { ev.stopPropagation(); });
    // Focus goes back to the frame: a focused select would take the next shortcut letter as
    // "jump to the class starting with it" (a relabel) instead of the review key.
    sel.addEventListener('change', function () { relabel(i, sel.value); canvas.focus({ preventScroll: true }); });
    return sel;
  }

  // A short state for the one-line rows.
  function shortState(b) {
    if (b.state === 'pending') {
      var r = resolved(b);
      if (mustDecide(b)) return el('span', 'chip warn', 'decide');
      return el('span', 'chip' + (r === 'rejected' ? ' bad' : ''), '→ ' + (r === 'rejected' ? 'reject' : 'accept'));
    }
    if (b.state === 'added') return el('span', 'chip drawn', 'drawn');
    return el('span', 'chip ' + (b.state === 'accepted' ? 'ok' : 'bad'), b.state);
  }

  // "Seen here": the reviewer's earlier verdict at the box's spot (repeatOf).
  function repeatChip(r) {
    var text = r.verdict ? 'seen ' + (r.verdict === 'rejected' ? '✗' : '✓') + r.n : 'seen ✓' + r.acc + ' ✗' + r.rej;
    var c = el('span', 'chip' + (r.verdict === 'rejected' ? ' bad' : (r.verdict ? ' ok' : '')), text);
    c.title = 'At this spot on this camera before: accepted ' + r.acc + ', rejected ' + r.rej + ' time(s)' +
      (r.verdict ? '' : ' (mixed: no suggestion)');
    return c;
  }

  // The chip of the box the current dataset check suggestion is about.
  function refineChip(i) {
    var c = el('span', 'chip refine', refineTag(refineRole(i)).trim());
    c.title = 'Dataset check: ' + (refineCur.l.why || 'a suggestion about this box') + ' (the card above answers it)';
    return c;
  }

  // The same chip in the selected box's entry: a tap shows what the suggestion says.
  function refineTerm(i) {
    var c = el('button', 'term chip refine', refineTag(refineRole(i)).trim());
    c.type = 'button';
    c.setAttribute('data-tip', 'Dataset check: ' + (refineCur.l.why || 'a suggestion about this box') + ' (the card answers it)');
    c.setAttribute('data-tip-id', 'box' + i + ':refine');
    return c;
  }

  // A box that is not selected: one row (number, class, state, score); a click selects it.
  function boxRow(b, i) {
    var li = el('li', 'compact st-' + b.state + ' lk-' + look(b));
    li.appendChild(el('span', 'swatch sw-' + look(b)));
    li.appendChild(el('span', 'bx-num', markOf(b) + String(i + 1)));
    li.appendChild(el('span', 'bx-name', b.label + (b.auto_label && b.auto_label !== b.label ? ' (' + b.auto_label + '?)' : '')));
    li.appendChild(shortState(b));
    if (isLikely(b)) li.appendChild(el('span', 'chip likely', 'likely'));
    if (isDismissed(b)) {
      var hc = el('span', 'chip', 'hidden');
      hc.title = hiddenWhy(b);
      li.appendChild(hc);
    }
    if (b.state !== 'pending' && !b._checked) li.appendChild(el('span', 'chip warn', 'to check'));
    if (dups.of[i] && dups.of[i].keeper !== i) li.appendChild(el('span', 'chip warn', 'dup'));
    else if (dups.near[i] != null) li.appendChild(el('span', 'chip warn', 'overlap'));
    var role = suggestionRole(i);
    if (role) li.appendChild(el('span', 'chip ' + (role === 'drop' ? 'bad' : 'ok'), role === 'drop' ? 'drop?' : 'keep'));
    else if (refineRole(i)) li.appendChild(refineChip(i));
    if (b.difficult) li.appendChild(el('span', 'chip warn', 'unsure'));
    var small = floorOf(b);
    if (small) li.appendChild(el('span', 'chip warn', small.chip));
    var rp = b.state === 'pending' ? repeatOf(b) : null;
    if (rp) li.appendChild(repeatChip(rp));
    li.appendChild(el('span', 'bx-score muted', fmtScore(b.score)));
    li.addEventListener('click', function () { select(i, oneColumn.matches && 'list'); });
    return li;
  }

  function boxItem(b, i) {
    if (i !== selected) return boxRow(b, i);
    var li = el('li', 'st-' + b.state + ' lk-' + look(b) + ' sel');
    var head = el('span', null);
    head.appendChild(el('span', 'swatch sw-' + look(b)));
    head.appendChild(document.createTextNode(markOf(b) + String(i + 1) + ' '));
    li.appendChild(head);
    li.appendChild(classSelect(b, i));
    var chips = el('span', 'bx-chips');
    var at = 'box' + i;
    chips.appendChild(stateChip(b, at));
    if (isLikely(b)) chips.appendChild(termChip('likely', 'likely', 'likely', at));
    if (isDismissed(b)) chips.appendChild(termChip('', 'hidden', 'hidden_box', at));
    if (b.state !== 'pending') chips.appendChild(b._checked ? el('span', 'chip ok', 'checked') : termChip('warn', 'to check', 'to_check', at));
    var t = triageChip(b, at);
    if (t) chips.appendChild(t);
    if (dups.of[i] && dups.of[i].keeper !== i) chips.appendChild(termChip('warn', 'dup', 'dup', at));
    else if (dups.near[i] != null) chips.appendChild(termChip('warn', 'overlap', 'overlap', at));
    var role = suggestionRole(i);
    if (role) chips.appendChild(el('span', 'chip ' + (role === 'drop' ? 'bad' : 'ok'), role === 'drop' ? 'drop?' : 'keep'));
    else if (refineRole(i)) chips.appendChild(refineTerm(i));
    if (b.difficult) chips.appendChild(termChip('warn', 'unsure', 'unsure', at));
    var small = floorOf(b);
    if (small) chips.appendChild(el('span', 'chip warn', small.chip));
    if (b.state === 'rejected' && b.reject_reason) chips.appendChild(el('span', 'chip bad', reasonText(b.reject_reason)));
    li.appendChild(chips);
    var ev = evidence(b);
    if (ev) li.appendChild(el('span', 'bx-note', ev));
    if (small) li.appendChild(el('span', 'bx-note', small.note));
    // Accept / reject / keep / delete and "It's a <auto label>" are the decision bar's buttons.
    li.addEventListener('click', function () { select(i, oneColumn.matches); });
    return li;
  }

  function renderSide() {
    boxList.textContent = '';
    var bs = boxes();
    dups = dupGroups();
    // Every change of the boxes (an edit, an undo, a new frame) redraws the list here.
    markBulkButtons(dups);
    suggestions = liveSuggestions();
    refineCur = currentRefine();
    // Likely boxes first, then the other flagged ones, the dismissed ones last; each keeps its
    // number (the one on the canvas).
    var order = [];
    var rank = function (b) { return isLikely(b) ? 0 : (isReview(b) ? 1 : (isDismissed(b) ? 3 : 2)); };
    [0, 1, 2, 3].forEach(function (r) {
      bs.forEach(function (b, i) { if (rank(b) === r) order.push(i); });
    });
    var offScreen = 0, unwanted = 0, putAway = 0;
    order.forEach(function (i) {
      if (isUnwanted(bs[i])) { unwanted++; return; }
      if (isPutAway(bs[i])) { putAway++; return; }
      if (!isShown(bs[i])) { offScreen++; return; }
      boxList.appendChild(boxItem(bs[i], i));
    });
    if (offScreen) {
      boxList.appendChild(el('li', 'muted', offScreen + ' box(es) of other classes hidden by "Show boxes of" (still saved).'));
    }
    if (unwanted) {
      boxList.appendChild(el('li', 'muted', unwanted + ' box(es) of classes you do not want (hidden or not in the class list) not shown (kept in the file; pending proposals of them are rejected on save).'));
    }
    if (bs.length === unwanted + putAway && cur) boxList.appendChild(el('li', 'muted', noHover.matches ? 'No box. Turn on Draw to draw one.' : 'No box. Drag on the image to draw one.'));
    emptyBox.checked = !!(cur && cur.labels.empty_confirmed);
    renderTools();
    renderDecision();
  }

  // "Show N hidden" under the card ("Accept likely" is in the card or the dock's Save row).
  function renderTools() {
    boxTools.textContent = '';
    var likely = boxes().filter(isLikely).length, n = dismissedCount();
    // (Accept likely itself is in the card's row under the answers, renderDecision.)
    // The bottom bar's copy (phones and tablets).
    if (likelyBar) {
      likelyBar.hidden = !likely;
      likelyBar.textContent = 'Accept likely (' + likely + ')';
      placeAcceptAll();
    }
    if (n) {
      var show = decideButton((dismissedOn ? 'Hide ' : 'Show ') + n + ' hidden', 'hidden', 'secondary', toggleDismissed);
      show.setAttribute('aria-pressed', dismissedOn ? 'true' : 'false');
      show.title = 'Boxes set aside unseen: by the auto-labelers for a score below ' + DISMISS_SCORE + ' (about 5% were real on public sets) or at a spot you keep rejecting, or by the size floor as too small. Accept one if it is real.';
      boxTools.appendChild(show);
    }
    boxTools.hidden = !n;
  }

  // The "Anything missing?" question, with the frame's dismissed boxes when they are off; its keys
  // filled in (K.fill), for the card's note as for the message line.
  function missingText() {
    var n = dismissedOn ? 0 : dismissedCount();
    var pick = isRandomPick() ? 'A random pick scores models, so it must be complete. ' : '';
    // In a quarter: which one, and that the look goes on.
    var where = quarter >= 0 ? QUARTER_NAMES[quarter] + ' quarter (' + (quarter + 1) + ' of 4). ' : '';
    if (noHover.matches) {
      return where + pick + 'Anything missing? Look over the whole frame and draw a missed object with Draw' +
        (n ? ' (' + n + ' hidden: Show them under the question)' : '') + '; Save & next saves.';
    }
    return K.fill(where + pick + 'Anything missing? Look over the whole frame and drag to draw a missed object; ' +
      (n ? n + ' hidden: {hidden} shows them; ' : '') + '{quarter} looks in four zoomed quarters' +
      (quarter >= 0 ? ' ({escape}: whole frame)' : '') + '; {save} saves.');
  }

  // Whether the next {save} of a reviewed frame asks "Anything missing?" first (save): once per
  // frame, always on a random pick, never on a frame confirmed empty.
  function willAskMissing() {
    return !!cur && (askMissing || isRandomPick()) && missingAsked !== cur.frame && !cur.labels.empty_confirmed;
  }

  // What saving does from here, its keys filled in (`tap`: the button's name): "saves", or the last
  // look first when save will ask for it.
  function saveSays(tap) {
    var key = tap ? 'Save & next' : '{save}';
    return K.fill(willAskMissing() ? key + ' first asks for a last look for missed objects; ' + key + ' again saves.' : key + ' saves.');
  }

  // The question's quarter look as a button (the touch UI has no {quarter}): Look in quarters, Next
  // quarter, and from the last one back to the whole frame.
  function quarterButtons() {
    var row = el('div', 'rv-q-btns');
    var text = quarter < 0 ? 'Look in quarters' : (quarter < 3 ? 'Next quarter' : 'Whole frame');
    var look = decideButton(text, 'quarter', 'secondary', lookQuarter);
    look.title = 'Small and distant objects are the ones most often missed: zoom to each quarter of the frame in turn (top left, top right, bottom left, bottom right), then the whole frame again';
    row.appendChild(look);
    return row;
  }

  // The frame's progress: the boxes the reviewer sees, undecided / decided but not checked / done.
  function progress() {
    var shown = boxes().filter(function (b) { return !isUnwanted(b) && isShown(b); });
    var u = shown.filter(function (b) { return b.state === 'pending'; }).length;
    var c = shown.filter(isUnchecked).length;
    return { total: shown.length, undecided: u, unchecked: c, done: shown.length - u - c };
  }

  // A button's key, in the one key chip (style.css `kbd.rv-key`, hidden without hover).
  function kbd(text) { return el('kbd', 'rv-key', text); }

  // One column: an answer keeps the frame where it was on the screen. Nothing over the frame
  // changes, yet a browser may move the page once the panel under it is rebuilt (scroll anchoring
  // to the rewritten card, iOS bringing the changed status lines into view): the page is put back
  // for a moment after each answer, unless a finger or the wheel moves it, or the page itself
  // scrolls on purpose (revealSelected, revealFrame).
  var frameHold = null;   // {top, until}: where the frame's stage was before the answer
  function holdFrame() {
    frameHold = oneColumn.matches && stage && !stage.hidden
      ? { top: stage.getBoundingClientRect().top, until: Date.now() + 700 } : null;
  }
  function keepFrame() {
    if (!frameHold) return;
    if (Date.now() > frameHold.until) { frameHold = null; return; }
    var d = stage.getBoundingClientRect().top - frameHold.top;
    if (Math.abs(d) > 0.5) window.scrollBy(0, d);
  }
  function settleFrame() {
    if (!frameHold) return;
    keepFrame();
    requestAnimationFrame(function () { keepFrame(); requestAnimationFrame(keepFrame); });
    setTimeout(keepFrame, 150);
    setTimeout(keepFrame, 400);
  }
  function releaseFrame() { frameHold = null; }
  window.addEventListener('scroll', keepFrame, { passive: true });
  ['touchmove', 'wheel', 'keydown'].forEach(function (t) { window.addEventListener(t, releaseFrame, { passive: true, capture: true }); });

  // A decision button with its key; the frame keeps the focus (the bar is rebuilt) and its place.
  // `action`: the key hint (review-keys.js), null for none.
  function decideButton(text, action, cls, onClick) {
    var b = button(text + ' ', function () { holdFrame(); onClick(); canvas.focus({ preventScroll: true }); settleFrame(); }, cls);
    if (action) b.appendChild(kbd(K.hint(action)));
    return b;
  }

  // One column while a box is selected and boxes still need a decision (or a check): the selected
  // box's main answers sit in the bar at the screen's foot, Save & next and its row go in the flow.
  // A suggestion on screen takes the bar with its answers (a dataset check's two, an overlap's
  // one): the card under the fold would hide them.
  function deciding() {
    if (!oneColumn.matches || !cur) return false;
    if (refineCur || adjusting() >= 0 || shownSuggestion()) return true;
    if (!boxes()[selected]) return false;
    var p = progress();
    return p.undecided + p.unchecked > 0;
  }

  // The card's first line, in fixed slots: `num` (Box 3 / 8; null: none, the line of a box whose
  // answers are in the bar, `rv-q-meta`), the question (`nodes`, one line, cut with an ellipsis;
  // the whole of it in the title), the score and the box's tier (`chip`).
  function qHead(num, nodes, score, chip) {
    var h = el('div', 'rv-q rv-q-head' + (num == null ? ' rv-q-meta' : ''));
    if (num != null) h.appendChild(el('span', 'rv-q-num', num));
    var q = el('span', 'rv-q-text');
    nodes.forEach(function (n) { q.appendChild(n); });
    h.title = q.textContent;
    h.appendChild(q);
    h.appendChild(el('span', 'rv-q-score', score));
    var t = el('span', 'rv-q-tier');
    if (chip) t.appendChild(chip);
    h.appendChild(t);
    return h;
  }

  // The selected box's tier at a glance (the colours of the legend): likely, flagged, unsure,
  // small, or what was decided. `at`: the chip's place (termChip).
  function tierChip(b, at) {
    if (b.difficult) return termChip('warn', 'unsure', 'unsure', at);
    if (b.source === 'human') return el('span', 'chip drawn', 'drawn');
    if (isDismissed(b)) return termChip('', 'hidden', 'hidden_box', at);
    if (b.state === 'rejected') return el('span', 'chip bad', 'rejected');
    if (b.state === 'accepted') return el('span', 'chip ok', 'accepted');
    if (isLikely(b)) return termChip('likely', 'likely ★', 'likely', at);
    if (isReview(b)) return termChip('warn', 'flagged ?', 'flagged', at);
    return Math.min(b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]) < 24 ? el('span', 'chip', 'small') : null;
  }

  // One column: the dock just changed (answers <-> Save row) or a new frame came: taps on it wait
  // DOCK_GUARD_MS, so a quick second tap on the last answer never lands on Save & next.
  var DOCK_GUARD_MS = 350, dockTimer = null;
  function guardDock() {
    if (!oneColumn.matches) return;
    root.classList.add('rv-dock-guard');
    if (dockTimer) clearTimeout(dockTimer);
    dockTimer = setTimeout(function () { dockTimer = null; root.classList.remove('rv-dock-guard'); }, DOCK_GUARD_MS);
  }

  // The HUD's box slots: "3 / 8 done" with its meter, and what is left (amber), all done (green).
  function setHudBoxes(p) {
    if (!hud) return;
    var has = !!cur;
    hudSet(hudEl.done, has ? p.done + ' / ' + p.total : '', has ? [el('span', 'rv-hud-unit', ' done')] : null);
    if (hudEl.meter) hudEl.meter.style.width = (has && p.total ? Math.round(100 * p.done / p.total) : 0) + '%';
    var todo = !has ? ['', ''] : (p.undecided ? [p.undecided + ' to decide', 'warn']
      : (p.unchecked ? [p.unchecked + ' to check', 'warn'] : (p.total ? ['all done', 'ok'] : ['no boxes', ''])));
    hudSet(hudEl.todo, todo[0]);
    if (hudEl.todo) {
      hudEl.todo.classList.toggle('warn', todo[1] === 'warn');
      hudEl.todo.classList.toggle('ok', todo[1] === 'ok');
    }
  }

  // A HUD value in its slot: the text (and `extra` nodes after it), or a dim dash when empty.
  function hudSet(e, text, extra) {
    if (!e) return;
    var empty = text == null || text === '';
    e.textContent = empty ? '—' : text;
    if (!empty && extra) extra.forEach(function (n) { e.appendChild(n); });
    e.classList.toggle('rv-empty', empty);
  }

  // One column, Save mode: the dock's head line (like the answers' one, so the dock keeps its height).
  function renderDockHead(p) {
    var head = saveBtn && saveBtn.parentNode.querySelector('.rv-dock-head');
    if (!head) return;
    var q = head.querySelector('.rv-bar-q'), n = head.querySelector('.rv-bar-count'), fill = head.querySelector('.rv-bar-meter > i');
    if (fill) fill.style.width = (p.total ? Math.round(100 * p.done / p.total) : 0) + '%';
    if (q) q.textContent = !cur ? '' : (p.undecided || p.unchecked ? 'No box selected: tap one'
      : (quarterOpen() ? 'Anything missing?' : (p.total ? 'Every box decided' : 'No box on this frame')));
    if (n) n.textContent = !cur ? '' : (p.undecided ? p.undecided + ' to decide' : (p.unchecked ? p.unchecked + ' to check' : (p.total ? 'all done' : '')));
  }

  // The decision card: the selected box's question, its answers, the frame's progress. Top to
  // bottom, each answer at the same place for every box and frame:
  // - the question's line (qHead, one line), then the answers in a fixed grid right under it (no
  //   box: a note of the grid's height in its place, two columns); one column while boxes need a
  //   decision, the six answers and the question are the bar at the screen's foot instead, and the
  //   card's line has the score, the tier and what found the box (the same height: sizeStage);
  // - a suggestion's block (overlap or dataset check: its one-line head, then its answers, then its
  //   evidence); one column: its answers are in the bar at the screen's foot, the block takes the
  //   card's second row (between the main answers and the others) when they are in the card;
  // - the row of what comes and goes after an answer: "It's a <class>" of the labelers, the class
  //   grid (two columns; one column: a sheet over the screen's foot), the reason chips after a
  //   rejection, one column Accept likely (while the bar holds the answers);
  // - the "why" text, which may take any height (two columns: the card keeps a minimum height,
  //   so the box list under it stays put).
  // A tooltip open on one of its chips (or the selected box's) follows the chip to its new copy.
  function renderDecision() {
    buildDecision();
    if (window.PrismTip) window.PrismTip.refresh();
  }
  function buildDecision() {
    decide.textContent = '';
    decideMore.textContent = '';
    // The card itself inside its slot (#rv-decide keeps the slot's minimum height, so the room a
    // short card leaves is under its border, not inside it).
    var card = el('div', 'rv-card');
    decide.appendChild(card);
    if (classSheet) classSheet.hidden = true;
    var more = decideMore;
    var oneCol = oneColumn.matches;
    var inBar = deciding();
    // The dock changes from the answers to the Save row (or back): taps on it wait a moment.
    if (root.classList.contains('rv-deciding') !== inBar) guardDock();
    root.classList.toggle('rv-deciding', inBar);
    if (decideBar) { barBtns.textContent = ''; decideBar.hidden = !inBar; }
    placeAcceptAll();
    placeSave(inBar);
    var p0 = progress();
    setHudBoxes(p0);
    renderDockHead(p0);
    if (!cur) {
      // The card keeps its size while the first frame comes (nothing under it moves then).
      if (oneCol) { decide.textContent = ''; return; }
      card.appendChild(qHead('', [document.createTextNode(noneShown ? 'No frame' : 'Loading…')], '', null));
      card.appendChild(el('div', 'rv-q-body rv-q-none'));
      return;
    }
    // The suggestion on screen (an overlap one first; a dataset check's only when none shows): its
    // answers take the bar while it shows one.
    var sugInBar = inBar && !!decideBar;
    var sugBlock = suggestionBlock(sugInBar);
    var refBlock = refineBlock(sugInBar);
    var block = sugBlock || refBlock || refineDoneBlock();
    var blockHasBar = sugInBar && !!(sugBlock || refBlock);
    var p = p0;
    var b = boxes()[selected];
    if (inBar) renderBarHead(b, p);
    var tap = noHover.matches;
    // What comes and goes under the answers (the order of the comment above).
    var tools = el('div', 'rv-q-tools');
    var why = [];
    var body = el('div', 'rv-q-body');
    var btns = null;
    if (!b) {
      var off = dismissedOn ? 0 : dismissedCount();
      // The card's line says where the frame is; the text in the answers' place what to do.
      var title = refBlock ? 'No box selected'
        : (p.undecided || p.unchecked ? 'No box selected'
          : (missingAsked === cur.frame ? 'Anything missing?' : (p.total ? 'Every box decided' : 'No box')));
      card.appendChild(qHead('', [document.createTextNode(title)], '', null));
      body.classList.add('rv-q-none');
      body.appendChild(el('div', 'rv-q-note', refBlock
        ? 'The dataset check proposes a box (dashed): ' + (blockHasBar ? 'its answers are at the foot of the screen.' : 'answer it below.')
        : (p.undecided || p.unchecked
          ? (tap ? 'Tap one, or turn on Draw to draw one.' : K.fill('{next-box} selects the next one; drag on the frame to draw one.'))
          : (missingAsked === cur.frame ? missingText()
            : (p.total ? saveSays(tap)
              : (tap ? 'Turn on Draw to draw one, or tick Confirmed empty below.' + (off ? ' ' + off + ' hidden.' : '')
                : K.fill('Drag on the frame to draw one, or {empty} confirms it empty.' + (off ? ' ' + off + ' hidden: {hidden} shows them.' : ''))))))));
      if (!refBlock && !p.undecided && !p.unchecked && quarterOpen()) body.appendChild(quarterButtons());
      card.appendChild(body);
    } else {
      var i = selected;
      var verb, yes, no;
      // The line's wordings are short (sideNeed keeps the longest of them whole, so they set the
      // panel's narrowest width): "Is this a <class>?" and "Accepted: <class>" the longest.
      if (b.source === 'human') { verb = 'Drawn: '; yes = 'Keep'; no = 'Delete'; }
      else if (b.state === 'accepted') { verb = 'Accepted: '; yes = 'Right, keep'; no = 'No, reject'; }
      // The line is short so the class always shows; the state is the chip at its end, why a box
      // was hidden the first thing on the "why" line.
      else if (isDismissed(b)) { verb = 'Is it a '; yes = 'Yes, accept'; no = 'No, reject'; }
      else if (b.state === 'rejected') { verb = 'Is it a '; yes = 'Yes, accept'; no = 'Keep rejected'; }
      else { verb = 'Is this a '; yes = 'Yes, ' + b.label; no = 'No, reject'; }
      var ask = verb.indexOf('Is') === 0 || verb.indexOf('is it') >= 0 ? '?' : '';
      // The answers: in the card, or (one column, deciding) all six in the bar at the foot, whose
      // head asks the question (renderBarHead): the card's line then has the score, the tier and
      // what found the box (filled in with the card's row, below).
      var inBarAll = inBar && !!decideBar && !blockHasBar;
      var head = inBarAll ? qHead(null, [], b.score != null ? fmtScore(b.score) : '', tierChip(b, 'card' + i))
        // The box's number only (the box list under the card counts them).
        : qHead('Box ' + (i + 1),
          [document.createTextNode(verb), el('strong', null, b.label), document.createTextNode(ask)],
          b.score != null ? fmtScore(b.score) : '', tierChip(b, 'card' + i));
      card.appendChild(head);
      card.appendChild(body);
      if (isDismissed(b)) why.push(b.reason === 'spot_dismissed' ? 'hidden at a spot you rejected' : (b.reason === 'size_floor' ? 'hidden as under the size floor' : 'hidden for its score'));
      if (b.auto_label && b.auto_label !== b.label) {
        why.push('auto-labelers say ' + b.auto_label + (b.auto_score != null ? ' (' + fmtScore(b.auto_score) + ')' : ''));
      }
      // (The score has its own slot on the line above.)
      if (b.triage === 'review' && b.why && b.why.length) why.push(b.why.join('; '));
      // Most verification errors are on small objects: say so (Zoom to box shows them large).
      if (Math.min(b.bbox[2] - b.bbox[0], b.bbox[3] - b.bbox[1]) < 24) why.unshift('small: check closely');
      if (b.difficult) why.unshift('marked unsure: kept out of training, its frame goes to held-out only, ignored by the benchmark');
      if (b.state === 'rejected' && b.reject_reason === 'too_small') why.unshift('too small: a real object, no negative; its frame goes to held-out only, ignored by the benchmark');
      if (b.state === 'rejected' && b.reject_reason) why.unshift('why: ' + reasonText(b.reject_reason));
      var rp = b.state === 'pending' ? repeatOf(b) : null;
      // The answers in a fixed grid: Yes | No, Real, parked | It's a…, Unsure | Too small (the
      // bar: three to a row); a missing one keeps its cell (an invisible stand-in), so the others
      // never move.
      btns = el('div', 'rv-q-btns rv-q-answers');
      var answers = inBarAll ? barBtns : btns;
      var hold = function () { var h = el('span', 'rv-q-ph'); h.setAttribute('aria-hidden', 'true'); return h; };
      answers.appendChild(decideButton(yes, 'accept', 'ok' + (rp && rp.verdict === 'accepted' ? ' suggest' : ''), acceptSelected));
      answers.appendChild(decideButton(no, 'reject', 'bad' + (rp && rp.verdict === 'rejected' ? ' suggest' : ''), rejectSelected));
      if (b.source !== 'human' && canPark(b.label)) {
        var parked = decideButton('Real, parked', 'park', 'ok', parkSelected);
        parked.title = 'A real object that stays put: accept it and remember the spot, so that auto-label runs accept it there (same class, a close match) unless the VLM sees nothing';
        answers.appendChild(parked);
      } else answers.appendChild(hold());
      var other = decideButton('It\'s a…', 'class', 'secondary', function () { classGrid = !classGrid; renderDecision(); });
      other.setAttribute('aria-expanded', classGrid ? 'true' : 'false');
      answers.appendChild(other);
      var unsure = decideButton(b.difficult ? 'Not unsure' : 'Unsure', 'unsure', 'secondary', toggleUnsure);
      unsure.title = 'A real object you cannot name for sure: kept out of training, its frame goes to held-out only, ignored by the benchmark';
      answers.appendChild(unsure);
      // A drawn box has nothing to reject: deleting it is the way out (Unsure still applies).
      if (b.source !== 'human') {
        var small = decideButton('Too small', null, 'secondary' + (b.reject_reason === 'too_small' ? ' active' : ''), tooSmall);
        small.title = 'A real object too small to label (same as reason ' + (reasonIndex('too_small') + 1) + ', Shift+' + (reasonIndex('too_small') + 1) +
          '): rejected but never a negative, its frame goes to held-out only, ignored by the benchmark';
        answers.appendChild(small);
      } else answers.appendChild(hold());
      if (!inBarAll) body.appendChild(btns);
      // The labelers' class: first under the fixed cells (one column: the card's row).
      if (b.auto_label && b.auto_label !== b.label) {
        var al = b.auto_label;
        tools.appendChild(decideButton('It\'s a ' + al, null, 'ok rv-q-wide', function () { relabelNext(i, al); }));
      }
      // The class grid: two columns under the answers; one column a sheet over the screen's foot
      // (fourteen classes are rows the card has no room for under the fold).
      if (classGrid) {
        var g = el('div', 'rv-q-classes');
        visible().forEach(function (c, n) {
          var cb = button('', function () { classGrid = false; relabelNext(i, c); canvas.focus({ preventScroll: true }); }, 'secondary' + (c === b.label ? ' active' : ''));
          if (n < 10) cb.appendChild(kbd(String((n + 1) % 10)));
          cb.appendChild(document.createTextNode(' ' + c));
          g.appendChild(cb);
        });
        if (oneCol && classSheet) showClassSheet(g, b, i);
        else tools.appendChild(g);
      }
      // A box drawn (or selected) during the quarter look: the look goes on from here.
      if (quarter >= 0 && quarterOpen()) more.appendChild(quarterButtons());
      var mate = dupPartner(i);
      if (mate >= 0) {
        var mb = boxes()[mate];
        var dl = el('div', 'rv-q-dup');
        dl.appendChild(el('span', null, 'Overlaps box ' + (mate + 1) + ' (' + mb.label + (mb.score != null ? ' ' + fmtScore(mb.score) : '') + ')' +
          (dups.of[i] ? (dups.of[i].keeper === i ? ', this one kept as the best' : '') : ', not near-identical: keep both if they are two objects')));
        dl.appendChild(decideButton('Reject as duplicate', 'duplicate', 'bad', function () { rejectWith(i, 'duplicate'); }));
        more.appendChild(dl);
      }
      // Repeats: what the reviewer decided at this spot before, and the spot on every frame.
      if (b.source !== 'human') {
        var sl = el('div', 'rv-q-spot');
        var since = parkedSince(b);
        if (since) {
          sl.appendChild(el('span', null, 'Parked here since ' + since));
          var live = parkedSpot(b);
          if (live) {
            var forget = button('Forget this spot', function () { forgetSpot(live); }, 'secondary');
            forget.title = 'Auto-label runs stop accepting boxes here. The boxes already accepted stay.';
            sl.appendChild(forget);
          }
        }
        if (rp && rp.verdict) {
          sl.appendChild(el('span', null, (rp.verdict === 'rejected' ? 'Rejected' : 'Accepted') + ' here ' + rp.n +
            ' time(s) before' + (rp.reason ? ' (' + reasonText(rp.reason) + ')' : '') +
            (rp.total > rp.n ? ', ' + (rp.total - rp.n) + ' the other way' : '')));
        } else if (rp) {
          // Mixed: say so, suggest nothing (the same spot holds a real object at times).
          sl.appendChild(el('span', 'muted', 'Here before: rejected ' + rp.rej + ', accepted ' + rp.acc +
            (rp.reason ? ' (rejected as ' + reasonText(rp.reason) + ')' : '') + ': look closely'));
        }
        var everywhere = b.state === 'rejected' || (b.state === 'pending' && rp && rp.verdict === 'rejected') ? 'reject'
          : (b.state === 'accepted' || (b.state === 'pending' && rp && rp.verdict === 'accepted') ? 'accept' : null);
        // A duplicate says nothing about the spot: another box stays on the object there. Too
        // small neither: a real object, and a bulk reject would take frames out of training.
        if (b.state === 'rejected' && (b.reject_reason === 'duplicate' || b.reject_reason === 'too_small')) everywhere = null;
        // A dismissed box: nobody decided, so there is no decision to spread.
        if (isDismissed(b)) everywhere = null;
        if (everywhere) {
          var eb = button((everywhere === 'reject' ? 'Reject' : 'Accept') + ' this spot on all ' + camOf(cur.frame) + ' frames…',
            function () { spotEverywhere(i, everywhere === 'accept'); }, 'secondary');
          eb.title = 'Every unreviewed ' + camOf(cur.frame) + ' frame: the pending ' + b.label + ' boxes at this spot are ' +
            (everywhere === 'reject' ? 'rejected' : 'accepted (a closer match: IoU 0.8, the same class)') + '. Counts first and asks.';
          sl.appendChild(eb);
        }
        if (sl.childNodes.length) more.appendChild(sl);
      }
    }
    // Accept likely in the card's row under the answers: two columns always, one column while the
    // bar holds the answers (the dock's Save row has it otherwise).
    var likely = boxes().filter(isLikely).length;
    if (likely && (!oneCol || inBar)) {
      var acc = decideButton('Accept likely (' + likely + ')', 'accept-likely', 'ok rv-q-likely', acceptLikely);
      acc.title = 'Accept every likely box (★) on this frame; the other boxes stay pending';
      tools.appendChild(acc);
    }
    // Why the box just rejected (or the selected rejected box) was wrong: optional chips, one row
    // (the full text is the tooltip; it scrolls sideways when they do not fit).
    var ri = reasonTarget();
    if (ri >= 0) {
      var rb = boxes()[ri];
      var rr = el('div', 'rv-q-reason');
      var cap = el('span', 'muted', (ri === selected ? 'Why?' : (ri + 1) + ' why?'));
      cap.title = 'Optional: why box ' + (ri + 1) + ' is wrong' + (touchUi.matches ? '' : ' (' + K.label('reason') + ')');
      rr.appendChild(cap);
      REASONS.forEach(function (r, n) {
        var cb = button('', function () { setReason(n); canvas.focus({ preventScroll: true }); },
          'secondary' + (rb.reject_reason === r[0] ? ' active' : ''));
        cb.title = r[1] + (touchUi.matches ? '' : ' (Shift+' + (n + 1) + ')');
        cb.appendChild(kbd(String(n + 1)));
        cb.appendChild(document.createTextNode(r[2]));
        rr.appendChild(cb);
      });
      tools.appendChild(rr);
      rr.setAttribute('data-scroll-cue', '');
    }
    var whyLine = null;
    if (why.length) {
      whyLine = el('div', 'rv-q-why muted', why.join(' · '));
      whyLine.title = why.join(' · ');
    }
    // One column, a box selected: the card's row (`rv-q-slot`, one row high, on screen above the row
    // of Back / Skip / Next; the card's first row while the bar holds the answers) holds, with the
    // answers in the card, the suggestion's block (between their two rows); else the tools; else the
    // why text, or what found the box. The rest follows, under the fold.
    if (oneCol && b) {
      var inGrid = btns.parentNode === body;
      var slot = el('div', 'rv-q-slot');
      // The suggestion in one row: its head line and the first line of its evidence (the whole
      // block follows the other answers).
      var mini = inGrid && block ? miniBlock(block) : null;
      var put = mini || (tools.childNodes.length ? tools : null);
      // The score the card's line already shows (the answers in the bar).
      var lineScore = inGrid ? '' : fmtScore(b.score);
      if (!put) {
        put = whyLine || el('div', 'rv-q-why muted', evidence(b, lineScore));
        put.classList.add('rv-q-clamp');
      }
      slot.appendChild(put);
      if (inGrid) btns.appendChild(slot); else body.appendChild(slot);
      // The answers in the bar: the card's line says what found the box, under the tools or the why
      // text in the row (the why text, when the tools take the row, follows whole under them: said
      // once).
      var metaText = inGrid ? null : head.querySelector('.rv-q-text');
      if (metaText) {
        metaText.textContent = put === tools || put === whyLine ? evidence(b, lineScore) : '';
        head.title = metaText.textContent;
      }
      if (block) card.appendChild(block);
      if (put !== tools && tools.childNodes.length) card.appendChild(tools);
      if (put !== whyLine && whyLine) card.appendChild(whyLine);
    } else if (oneCol) {
      // No box: the tools under the note, then the suggestion.
      if (tools.childNodes.length) card.appendChild(tools);
      if (block) card.appendChild(block);
      if (whyLine) card.appendChild(whyLine);
    } else {
      // Two columns: the suggestion's answers right under the box's, then the rest.
      if (block) card.appendChild(block);
      if (tools.childNodes.length) card.appendChild(tools);
      if (whyLine) card.appendChild(whyLine);
    }
    if (ri >= 0) {
      var rrow = decide.querySelector('.rv-q-reason');
      if (rrow) PrismLive.scrollCue(rrow);
    }
    // A suggestion's whole question under its answers when its one line cuts it.
    Array.prototype.forEach.call(decide.querySelectorAll('.rv-q-sug-full'), function (f) {
      var q = f.parentNode.querySelector('.rv-q-sug-q');
      f.hidden = !q || q.scrollWidth <= q.clientWidth + 1;
    });
    // Stacked boxes on the frame (in the progress line): keep the best of each stack, the rest
    // go as duplicates.
    var repeats = repeatRejects().length;
    var repeatBtn = null;
    if (repeats >= REPEAT_MIN) {
      repeatBtn = decideButton('Reject ' + repeats + ' repeats', null, 'secondary', rejectRepeats);
      repeatBtn.title = 'Reject the pending boxes of this frame that sit where you rejected boxes of this camera before';
    }
    var extra = dupDrops(dups).length;
    var stackBtn = null;
    if (extra) {
      stackBtn = decideButton('Reject ' + extra + ' stacked dup' + (extra === 1 ? '' : 's'), 'keep-best', 'secondary', rejectDuplicates);
      stackBtn.title = 'Keep the best box of each of the ' + dups.groups.length + ' stack(s) of overlapping boxes, reject the others as duplicates';
    }
    // Overlapping boxes that are no stack: the reviewer's call, named so they can be found (the
    // boxes carry the `overlap` chip, the decision bar names the partner, {duplicate} works on
    // them).
    var lapping = (dups.overlaps || []).filter(function (o) { return boxes()[o[0]] && boxes()[o[1]]; });
    var lapNote = null;
    if (lapping.length) {
      lapNote = el('span', 'muted', 'Overlap: ' + lapping.slice(0, 3).map(function (o) { return (o[0] + 1) + '+' + (o[1] + 1); }).join(', ') +
        (lapping.length > 3 ? ' +' + (lapping.length - 3) + ' more' : ''));
      lapNote.title = 'These boxes of one object overlap or sit inside each other. Select one: ' +
        (touchUi.matches ? 'Reject as duplicate or No, reject under the question' : K.fill('{duplicate} rejects it as a duplicate, {reject} rejects it as wrong')) +
        '. Saving with both kept stops flagging the frame.';
    }
    // The HUD and the dock show the progress: the card keeps the stack / repeat tools.
    if (stackBtn || repeatBtn || lapNote) {
      var line = el('div', 'rv-progress');
      var row = el('div', 'rv-progress-row');
      if (lapNote) row.appendChild(lapNote);
      if (stackBtn) row.appendChild(stackBtn);
      if (repeatBtn) row.appendChild(repeatBtn);
      line.appendChild(row);
      more.appendChild(line);
    }
  }

  // One column: a suggestion block in one row of the card (the slot between the main answers and
  // the others): its head line, then the first line of what it says.
  function miniBlock(block) {
    var m = el('div', block.className + ' rv-q-sug-mini');
    m.setAttribute('aria-hidden', 'true');
    var head = block.querySelector('.rv-q-sug-head');
    if (head) m.appendChild(head.cloneNode(true));
    var text = block.querySelector(':scope > .muted');
    if (text) m.appendChild(el('div', 'muted rv-q-sug-line', text.textContent));
    return m;
  }

  // One column: the class grid as a sheet over the screen's foot, its bottom on the row of Back /
  // Skip / Next (out of the flow: nothing moves). A class, Close, It's a… again or Esc ends it.
  var classSheet = null;
  if (root) {
    classSheet = el('div', 'rv-class-sheet');
    classSheet.hidden = true;
    classSheet.setAttribute('role', 'dialog');
    classSheet.setAttribute('aria-label', 'Choose the class');
    root.appendChild(classSheet);
  }
  function showClassSheet(g, b, i) {
    classSheet.textContent = '';
    var head = el('div', 'rv-class-sheet-head');
    head.appendChild(el('span', null, 'Box ' + (i + 1) + ' (' + b.label + ') is a…'));
    var close = button('Close', function () { classGrid = false; renderDecision(); canvas.focus({ preventScroll: true }); }, 'secondary');
    head.appendChild(close);
    classSheet.appendChild(head);
    classSheet.appendChild(g);
    var nav = moreRow ? moreRow.getBoundingClientRect() : null;
    var foot = nav && nav.height ? window.innerHeight - nav.top : 0;
    classSheet.style.bottom = Math.max(0, Math.round(foot)) + 'px';
    classSheet.hidden = false;
  }

  // The bar's head: which box the answers are about and how far the frame is, pinned at the
  // screen's foot with them (the card with the full question may be under the fold).
  function renderBarHead(b, p) {
    barHead.textContent = '';
    var meter = el('span', 'rv-bar-meter');
    var fill = el('i');
    fill.style.width = (p.total ? Math.round(100 * p.done / p.total) : 0) + '%';
    meter.appendChild(fill);
    barHead.appendChild(meter);
    var q = el('span', 'rv-bar-q');
    // An overlap suggestion's answer is under it: what it suggests.
    var g = shownSuggestion();
    if (g) {
      q.textContent = suggestionText(g);
      barHead.appendChild(q);
      barHead.appendChild(el('span', 'rv-bar-count', suggestions.length > 1 ? (suggestions.indexOf(g) + 1) + ' of ' + suggestions.length + ' suggestions' : 'overlap check'));
      barHead.title = p.done + ' of ' + p.total + ' boxes done';
      return;
    }
    var card = refineCur ? R.refineCard(refineCur.l, boxes(), true) : null;
    if (card) {
      // The answers under it are the suggestion's.
      q.textContent = card.short;
      barHead.appendChild(q);
      barHead.appendChild(el('span', 'rv-bar-count', refineCur.k + ' of ' + refineCur.n + ' suggestions'));
      barHead.title = p.done + ' of ' + p.total + ' boxes done';
      return;
    }
    if (b) {
      // The box's number (as on the canvas and in the list), never "of N": that read as progress;
      // the bar's count says what is left to decide.
      q.appendChild(document.createTextNode('Box ' + (selected + 1) + ' · '));
      // A hidden box was set aside, not rejected by anyone: it is asked about by its tier.
      var hidden = isDismissed(b);
      var state = b.source === 'human' ? 'drawn ' : (hidden ? 'hidden ' : (b.state === 'accepted' ? 'accepted '
        : (b.state === 'rejected' ? 'rejected ' : '')));
      if (state) q.appendChild(document.createTextNode(state));
      q.appendChild(el('strong', null, b.label));
      if (!state || hidden) q.appendChild(document.createTextNode('?'));
    }
    barHead.appendChild(q);
    barHead.appendChild(el('span', 'rv-bar-count', p.undecided ? p.undecided + ' to decide'
      : (p.unchecked ? p.unchecked + ' to check' : 'all done')));
    barHead.title = p.done + ' of ' + p.total + ' boxes done';
  }

  function refresh() { renderSide(); draw(); }

  // Scrolls the box list so the selected box is in view; `page`: the page too, as little as needed
  // (not on a canvas click, which would move the frame under the pointer).
  function revealSelected(page) {
    var li = boxList.querySelector('li.sel');
    if (!li) return;
    var lr = li.getBoundingClientRect(), br = boxList.getBoundingClientRect();
    // An entry taller than the list shows from its top (its class select).
    if (lr.top < br.top || lr.height > br.height) boxList.scrollTop += lr.top - br.top - 4;
    else if (lr.bottom > br.bottom) boxList.scrollTop += lr.bottom - br.bottom + 4;
    // The page too when the decision card is off screen (one column: the panel does not stick).
    if (page) {
      var dr = decide.getBoundingClientRect();
      if (oneColumn.matches) {
        // A box tapped in the list (`page` 'list', the list being under the card): the work area
        // back where a new frame lands it (revealFrame), the frame in sight with the answers. Else
        // the answers are in the bar at the screen's foot while boxes need a decision: the page
        // stays put, so the frame and the buttons are where they were for the next answer; only a
        // card scrolled away above is brought back.
        if (page === 'list') {
          if (Math.abs(window.pageYOffset - fitScroll) > 1) { releaseFrame(); window.scrollTo(window.pageXOffset, fitScroll); }
        } else if (!(decideBar && !decideBar.hidden) && dr.top < 0) { releaseFrame(); decide.scrollIntoView({ block: 'start' }); }
      } else if (dr.top < 0 || dr.bottom > window.innerHeight) decide.scrollIntoView({ block: 'nearest' });
    }
  }

  // The work area fits the window under what the page shows above it, so loading the page scrolls
  // nothing (the top bar, the title, the counts and the filters stay in sight). Two columns:
  // `--rv-fit` on #review (style.css: the stage's and the side panel's height) is the window's
  // height from the grid's place on the page down, less FIT_GAP. One column: the frame box's height
  // counts the room over the HUD (the top bar) in. Only when that leaves the work area too little
  // room (an open Filters card, a short window, a phone on its side: under FIT_MIN of the window on
  // two columns, a frame under MIN_STAGE on one) is it sized for the window as before and a new
  // frame scrolls the page down to it (`fitScroll`, the page's scroll then; revealFrame).
  var FIT_GAP = 8, FIT_MIN = 0.6;
  var fitScroll = 0;
  function docTop(e) { return e.getBoundingClientRect().top + window.pageYOffset; }
  function setVar(e, k, v) { if (e && e.style.getPropertyValue(k) !== v) e.style.setProperty(k, v); }

  // One column: the frame box's height (`--rv-stage-h`) is the tallest frame's this viewer has
  // seen (its ratio kept in storage, `stage-ar`), so a frame of a wider ratio letterboxes and the
  // HUD, the buttons and the card under it never move: the overview (when shown: `ovNarrow`,
  // following) and the frame at the stylesheet's sizes, at most STAGE_CAP of the small viewport
  // height. Two columns: the stylesheet sizes the box (the stage between the HUD and the tool row),
  // and with no width kept the side panel takes the width that leaves the frame that height
  // (`--rv-side-auto`, at least what its rows need, sideNeed, and SIDE_AUTO_MIN, the narrowest of
  // review-panel-width.js; at most SIDE_AUTO_MAX, its default, or what they need).
  var STAGE_CAP = 0.6, MIN_STAGE = 0.4, MIN_ROWS = 0.3, OV_SHARE = 0.26, FRAME_SHARE_OV = 0.48, FRAME_SHARE = 0.6, OV_GAP = 4.8;
  var SIDE_AUTO_MIN = 280, SIDE_AUTO_MAX = 400, SIDE_NEED_MAX = 520;
  // CSS px before anything is laid out to measure: the card's line and its row (style.css
  // .rv-q-head, .rv-q-slot, the card's padding: cardPeek); the dock.
  var CARD_PEEK = 84, DOCK_MIN = 120;
  var cardPeekSeen = 0, aboveSeen = null, sideFloor = SIDE_AUTO_MIN;
  var stageAr = parseFloat(prefText('stage-ar')) || 0;
  var svhProbe = el('div', 'rv-svh-probe');
  svhProbe.setAttribute('aria-hidden', 'true');
  document.body.appendChild(svhProbe);
  function shown(e) { return !!e && e.offsetParent !== null; }

  // One column: from the card's top to the foot of its first row (the slot while the bar holds the
  // answers, else the answers' first row and the gap under it). It is kept on screen over Back /
  // Skip / Next, so the next row starts at the bars' top edge: never a sliver of it. The two are
  // the same height (style.css: `.rv-q-meta` is a `.rv-q-head`, the slot's margin the answers' gap),
  // so the card changing from one to the other in a frame cuts nothing either.
  function cardPeek() {
    if (shown(decide)) {
      var top = decide.getBoundingClientRect().top, foot = 0;
      var slot = decide.querySelector('.rv-q-body > .rv-q-slot');
      var first = slot ? null : decide.querySelector('.rv-q-answers > button');
      if (slot) foot = slot.getBoundingClientRect().bottom;
      else if (first) foot = first.getBoundingClientRect().bottom + (parseFloat(window.getComputedStyle(first.parentNode).rowGap) || 0);
      if (foot > top) cardPeekSeen = Math.ceil(foot - top);
    }
    return cardPeekSeen || CARD_PEEK;
  }

  // Two columns, no width kept: the narrowest panel that shows its buttons and the card's question
  // whole (no "Ba…", no "I…"): the foot's grid (Back … Keys), the answers' grid and the question's
  // line, each item at its min-content width (`width: min-content` for one layout: a one-line item,
  // `white-space: nowrap`, at its whole line; the foot's second row, which wraps, at its longest
  // word) over the grid's columns. It only grows in a page's life (a longer class name widens the
  // panel once), so the next box never moves the frame; at most SIDE_NEED_MAX (style.css holds it
  // under 60% too).
  function gridNeed(g, items, widths) {
    var cs = window.getComputedStyle(g);
    var n = cs.gridTemplateColumns.split(' ').length, gap = parseFloat(cs.columnGap) || 0, col = 0;
    items.forEach(function (it, k) {
      var c = window.getComputedStyle(it), s = parseInt(c.gridColumnStart, 10), e = parseInt(c.gridColumnEnd, 10);
      if (e < 0) e += n + 2;
      var span = s > 0 && e > s ? e - s : 1;
      col = Math.max(col, (widths[k] - (span - 1) * gap) / span);
    });
    return n * col + (n - 1) * gap;
  }
  function sideNeed() {
    var side = grid.querySelector('.review-side');
    if (!side) return sideFloor;
    var groups = [side.querySelector('.rv-actions'), decide.querySelector('.rv-q-answers')].filter(shown).map(function (g) {
      return { g: g, w: g.getBoundingClientRect().width, items: Array.prototype.filter.call(g.querySelectorAll('button'), shown) };
    });
    // The question's longest wordings ("Is this a <class>?", "Accepted: <class>") for every class
    // the frame's boxes have or may be given, one per line in a stand-in beside the question:
    // whichever box is selected later in the frame, its line is whole too.
    var head = decide.querySelector('.rv-q-head:not(.rv-q-meta)'), text = head && head.querySelector('.rv-q-text');
    var sideW = side.getBoundingClientRect().width, textW = 0, probe = null;
    var all = [];
    groups.forEach(function (x) { all = all.concat(x.items); });
    if (shown(text) && cur) {
      textW = text.getBoundingClientRect().width;
      probe = el('span', 'rv-q-text');
      probe.setAttribute('aria-hidden', 'true');
      probe.style.position = 'absolute';
      probe.style.visibility = 'hidden';
      visible().concat(boxes().map(function (b) { return b.label; })).forEach(function (c, n) {
        [['Is this a ', '?'], ['Accepted: ', '']].forEach(function (w, m) {
          if (n || m) probe.appendChild(el('br'));
          probe.appendChild(document.createTextNode(w[0]));
          probe.appendChild(el('strong', null, c));
          probe.appendChild(document.createTextNode(w[1]));
        });
      });
      head.appendChild(probe);
      all.push(probe);
    }
    var was = all.map(function (e) { return e.style.width; });
    all.forEach(function (e) { e.style.width = 'min-content'; });
    var widths = all.map(function (e) { return e.getBoundingClientRect().width; });
    all.forEach(function (e, k) { e.style.width = was[k]; });
    if (probe) probe.remove();
    var need = 0, k = 0;
    groups.forEach(function (x) {
      need = Math.max(need, gridNeed(x.g, x.items, widths.slice(k, k + x.items.length)) + sideW - x.w);
      k += x.items.length;
    });
    if (probe) need = Math.max(need, sideW - textW + widths[k]);
    sideFloor = Math.min(SIDE_NEED_MAX, Math.max(sideFloor, Math.ceil(need)));
    return sideFloor;
  }

  // `keep` (a part over the work area changed size, queueFit): one column keeps the way the work
  // area sits (fitted under the top bar, or scrolled to: then the browser keeps what is on screen
  // where it is) and only gives the frame what the change gave or took, so the rows under it stay
  // where they are.
  function sizeStage(keep) {
    if (!frameBox) return;
    var ar = FW / FH;
    if (cur && ar > 0 && (!stageAr || ar < stageAr)) {
      stageAr = ar;
      setPrefText('stage-ar', String(Math.round(ar * 1000) / 1000));
    }
    var hh = function (e) { return e ? e.getBoundingClientRect().height : 0; };
    if (!oneColumn.matches) {
      if (frameBox.style.getPropertyValue('--rv-stage-h')) frameBox.style.removeProperty('--rv-stage-h');
      // The frame box is as tall as the tallest frame seen needs at the editor's width (style.css,
      // at most the stage's room), so the tool row sits right under the frame and stays put when a
      // frame of another ratio letterboxes in it.
      var sa = Math.min(stageAr || ar, ar);
      setVar(frameBox, '--rv-stage-ar', String(Math.round(sa * 1000) / 1000));
      if (!grid) return;
      var vh = window.innerHeight, top = docTop(grid), room = vh - top - FIT_GAP;
      fitScroll = room >= FIT_MIN * vh ? 0 : Math.max(0, Math.round(top - FIT_GAP));
      var fit = Math.round(fitScroll ? vh - 2 * FIT_GAP : room);
      setVar(root, '--rv-fit', fit + 'px');
      // The stage's parts over and under the frame box (HUD, tool row, legend) keep their heights.
      var legend = stage && stage.querySelector('.rv-legend');
      if (stage && legend && !frameBox.hidden) {
        var st = stage.getBoundingClientRect(), fb = frameBox.getBoundingClientRect();
        var fixed = (fb.top - st.top) + (legend.getBoundingClientRect().bottom - fb.bottom);
        var gap = parseFloat(window.getComputedStyle(grid).columnGap) || 0;
        var side = Math.round(grid.clientWidth - gap - Math.max(0, fit - fixed) * sa);
        var floor = sideNeed();
        setVar(grid, '--rv-side-auto', clamp(side, floor, Math.max(floor, SIDE_AUTO_MAX)) + 'px');
      }
      return;
    }
    if (root.style.getPropertyValue('--rv-fit')) root.style.removeProperty('--rv-fit');
    // The tallest frame shape seen (stageAr, kept): a 16:9 camera gets a 16:9 box, no black band;
    // the first 4:3 frame grows it once and it stays.
    var a = Math.min(stageAr || ar, ar);
    var w = frameBox.clientWidth || window.innerWidth, svh = svhProbe.offsetHeight || window.innerHeight;
    var h = ovNarrow && followPref()
      ? Math.round(Math.min(w / a, OV_SHARE * svh)) + OV_GAP + Math.min(w / a, FRAME_SHARE_OV * svh)
      : Math.min(w / a, FRAME_SHARE * svh);
    // What else is on one screen, as laid out: over the frame box the HUD (`lead`); under it the
    // view buttons (`toolsFoot`), the legend, the message line and the card's first row
    // (`between` + cardPeek); stuck at the foot Back / Skip / Next and the dock (`stack`); and over
    // the HUD the top bar, the title, the counts and the filters (`above`; on a phone the parts
    // only Details shows never count: opening Details moves the page, it never sizes it again).
    var dock = Math.max(hh(decideBar), hh(saveBtn && saveBtn.closest('.rv-actions-main'))) || DOCK_MIN;
    var stack = dock + hh(moreRow);
    var box = frameBox.getBoundingClientRect(), hudTop = hud ? hud.getBoundingClientRect().top : box.top;
    var lead = box.top - hudTop;
    var tools = root.querySelector('.rv-tools');
    var toolsFoot = shown(tools) ? tools.getBoundingClientRect().bottom - box.bottom : hh(tools) + 5;
    var between = shown(decide) ? decide.getBoundingClientRect().top - box.bottom
      : toolsFoot + hh(stage && stage.querySelector('.rv-legend')) + hh(msg) + 12;
    var rest = lead + between + cardPeek() + stack;
    var above = hud ? docTop(hud) : 0;
    if (root.classList.contains('rv-info-open') && aboveSeen != null) above = aboveSeen; else aboveSeen = above;
    if (keep && fitScroll) return;
    var minH = MIN_STAGE * svh, room1 = svh - rest - above, cap;
    if (room1 >= minH || keep) {
      // All of it under the top bar (a change over it after the frame came: the frame gives or
      // takes the difference, down to a quarter of the window).
      fitScroll = 0;
      cap = Math.max(keep ? 0.25 * svh : 0, Math.min(STAGE_CAP * svh, room1));
    } else {
      // Scrolled to: the HUD 4 px under the window's top, then the frame and every row down to the
      // card's; when even that leaves the frame under MIN_ROWS (a phone on its side), the frame
      // and the view buttons only, which end where the bars at the foot begin (the legend, the
      // message and the card under the bars, a scroll away: no row cut by them).
      fitScroll = Math.max(0, Math.round(above - 4));
      var all = svh - 4 - rest;
      if (all >= MIN_ROWS * svh) cap = Math.min(STAGE_CAP * svh, all);
      else h = cap = Math.max(0, svh - 4 - lead - toolsFoot - stack);
    }
    var ov = Math.round(Math.min(w / a, OV_SHARE * svh)) + 'px';
    setVar(frameBox, '--rv-ov-h', ov);
    setVar(frameBox, '--rv-stage-h', Math.round(Math.min(h, cap)) + 'px');
  }

  // A new frame lands at the same place: the page's top (nothing scrolled: the work area fits under
  // what is above it), or where sizeStage's fitScroll puts the work area when it does not (one
  // column the HUD 4 px under the window's top, two columns the grid FIT_GAP under it). The box
  // list starts at its top.
  function revealFrame() {
    releaseFrame();
    boxList.scrollTop = 0;
    sizeStage();
    revealSelected();
    if (Math.abs(window.pageYOffset - fitScroll) > 0.5) window.scrollTo(window.pageXOffset, fitScroll);
    // A message said before the frame landed (a save's note) is seen where the page is now.
    fitMsg();
  }

  // What is over the work area changes height (the Train strip filled in after the page loads, a
  // job's progress, the Filters card opened or closed): the work area fits again (sizeStage
  // `keep`), once per animation frame, never during a drag on the frame, the overview or the
  // panel's edge (right after it). Nothing scrolls until the next frame comes (revealFrame).
  function dragging() { return !!gesture || !!ovDrag || (!!grid && grid.classList.contains('rv-resizing')); }
  var fitQueued = false, fitAfterDrag = false;
  function queueFit() {
    if (fitQueued) return;
    fitQueued = true;
    window.requestAnimationFrame(function () {
      fitQueued = false;
      if (dragging()) { fitAfterDrag = true; return; }
      sizeStage(true);
    });
  }
  ['pointerup', 'pointercancel'].forEach(function (t) {
    document.addEventListener(t, function () {
      if (!fitAfterDrag) return;
      fitAfterDrag = false;
      window.setTimeout(queueFit, 0);
    }, true);
  });
  if (window.ResizeObserver) {
    var aboveSizes = new window.ResizeObserver(queueFit);
    ['.topbar', '#file-notice', '.train-title', '#train-strip', '.rv-bar', '#rv-al-progress', '#rv-al-status', '#rv-filters-card'].forEach(function (q) {
      var e = document.querySelector(q);
      if (e) aboveSizes.observe(e);
    });
  }

  // ---- edits --------------------------------------------------------------------------------

  // `sameBox`: whether the selection stays on the same box (default: the same box object; with
  // none, the same index).
  function select(i, page, sameBox) {
    var was = selected, wasBox = boxes()[selected];
    selected = (i >= 0 && i < boxes().length) ? i : -1;
    var now = boxes()[selected];
    var same = sameBox != null ? sameBox : (now ? now === wasBox : selected === was);
    // The lit edge was the old box's (the next pointer move finds the new one's).
    if (!same) hoverEdge = null;
    // Touch: the reason chips stay until the selection moves on; Redraw is of the box it started on.
    if (reasonAsk && !reasonAsk.timer && selected !== reasonAsk.sel) clearReason(true);
    if (taps && taps.kind === 'redraw' && selected !== taps.idx) cancelTaps();
    // The selected box (or a proposed one: viewTarget), framed as the viewer chose (followTarget):
    // another box after a pan, a pinch or the wheel is zoomed to; the same box keeps the view.
    followTarget(viewTarget(), same);
    refresh();
    revealSelected(page);
  }

  // Deciding a box (also confirming an earlier decision) checks it and moves the selection on to
  // the next box to review, then to the next decided box to double-check (if any).
  // `why`: the reviewer's reason for a rejection (markRejected).
  function setState(i, state, why) {
    var b = boxes()[i];
    if (!b) return;
    endDrag();   // its button, reached with Tab and Enter
    // Confirming a box already checked in that state only moves on (no undo step).
    if (!(b.state === state && b._checked)) {
      snapshot();
      if (state === 'rejected') markRejected(b, why);
      else { b.state = state; b._checked = true; delete b.reject_reason; endDismissal(b); }
      if (state !== 'rejected' && cur.labels.empty_confirmed) cur.labels.empty_confirmed = false;
    }
    var next = nextUndecided(i);
    select(next >= 0 ? next : i, true);
    sayProgress();
  }

  // Reject box `i` (`why`: the reason, see markRejected), then the next box; without a reason,
  // the decision bar offers the reason chips for a few seconds (never required: rejecting stays
  // one key).
  function rejectWith(i, why) {
    setState(i, 'rejected', why);
    var b = boxes()[i];
    if (!why && b && b.state === 'rejected' && b.source !== 'human') offerReason(i);
  }

  // Why a box was wrong (`reject_reason`, Shift+1-9), for hard-negative mining: the value, the
  // text, the chip's short text.
  var REASONS = [
    ['false_positive', 'nothing there', 'nothing'],
    ['insect_web', 'insect / web', 'insect'],
    ['rain_snow', 'rain / snow', 'rain'],
    ['ir_glare', 'IR glare / lights', 'glare'],
    ['reflection', 'reflection / picture', 'reflection'],
    ['static_object', 'part of the scene', 'scene'],
    ['other_object', 'other kind of object', 'other'],
    ['too_small', 'too small to tell', 'tiny'],
    ['duplicate', 'duplicate', 'dup']
  ];
  var REASON_MS = 4000;
  var reasonAsk = null;   // {frame, i, sel, timer}: the chips offered after a rejection

  function reasonIndex(r) {
    for (var n = 0; n < REASONS.length; n++) if (REASONS[n][0] === r) return n;
    return -1;
  }

  function reasonText(r) {
    for (var n = 0; n < REASONS.length; n++) if (REASONS[n][0] === r) return REASONS[n][1];
    return r;
  }

  function offerReason(i) {
    clearReason(true);
    // A finger needs longer than a key: on touch the chips stay until the selection changes or the
    // frame is saved (select, loadFrame), no timer.
    reasonAsk = {
      frame: cur.frame, i: i, sel: selected,
      timer: touchUi.matches ? null : setTimeout(function () { clearReason(); }, REASON_MS)
    };
    renderDecision();
  }

  function clearReason(quiet) {
    if (!reasonAsk) return;
    if (reasonAsk.timer) clearTimeout(reasonAsk.timer);
    reasonAsk = null;
    if (!quiet) renderDecision();
  }

  // The box the reason chips apply to: the one just rejected (while offered), else the selected
  // box when it is a rejected model / auto box; -1 for none.
  function reasonTarget() {
    if (!cur) return -1;
    var a = reasonAsk && reasonAsk.frame === cur.frame ? boxes()[reasonAsk.i] : null;
    if (a && a.state === 'rejected') return reasonAsk.i;
    var b = boxes()[selected];
    return b && b.state === 'rejected' && b.source !== 'human' ? selected : -1;
  }

  // Reason `n` of REASONS on the target box (again: cleared).
  function setReason(n) {
    var i = reasonTarget(), r = REASONS[n], b = boxes()[i];
    if (!b || !r) return;
    snapshot();
    endDismissal(b);
    if (b.reject_reason === r[0]) delete b.reject_reason; else b.reject_reason = r[0];
    say('Box ' + (i + 1) + ' rejected' + (b.reject_reason ? ': ' + r[1] : '') + '.');
    clearReason(true);
    refresh();
  }

  // The Too small button: the selected box is a real object too small to label. Rejected with
  // reason too_small, which makes it an ignore region (LabelBox::is_ignore), no hard negative. On
  // a box already rejected only the reason changes (again: cleared, like its reason chip), since
  // setState leaves a confirmed rejection as it is.
  function tooSmall() {
    var i = selected, b = boxes()[i];
    if (!b) { say('No box selected: {next-box} selects one.'); return; }
    if (b.state !== 'rejected') { rejectWith(i, 'too_small'); return; }
    snapshot();
    endDismissal(b);
    if (b.reject_reason === 'too_small') delete b.reject_reason; else b.reject_reason = 'too_small';
    say('Box ' + (i + 1) + ' rejected' + (b.reject_reason ? ': ' + reasonText('too_small') : '') + '.');
    clearReason(true);
    refresh();
  }

  // {unsure}: the selected box is a real object the reviewer cannot name for sure (VOC
  // "difficult"): an ignore region (LabelBox::is_ignore), so kept out of training, its frame
  // held-out only, ignored by the benchmark; then the next box. Again on an unsure box: no longer
  // unsure (its decision stays).
  function toggleUnsure() {
    var b = boxes()[selected];
    if (!b) { say('No box selected: {next-box} selects one.'); return; }
    snapshot();
    if (b.difficult) {
      delete b.difficult;
      refresh();
      say('Box ' + (selected + 1) + ' no longer marked unsure.');
      return;
    }
    b.difficult = true;
    delete b.reject_reason;
    endDismissal(b);
    b.state = b.source === 'human' ? 'added' : 'accepted';
    b._checked = true;
    if (cur.labels.empty_confirmed) cur.labels.empty_confirmed = false;
    var next = nextUndecided(selected);
    select(next >= 0 ? next : selected, true);
    sayProgress();
  }

  // The non-drawn boxes of the stacks that are not their keeper.
  function dupDrops(d) { return R.dupDrops(d, boxes()); }

  // Of those, the pending ones: what saving or {accept-proposals} would otherwise accept as new
  // duplicates.
  function pendingDupDrops(d) { return R.pendingDupDrops(d, boxes()); }

  // {keep-best}: keep the best box of each stack, reject the others as duplicates (one undo step).
  function rejectDuplicates() {
    if (!cur) return;
    var d = dupGroups(), drop = dupDrops(d);
    if (!drop.length) { say('No stacked boxes to reject on this frame.'); return; }
    snapshot();
    drop.forEach(function (k) { markRejected(boxes()[k], 'duplicate'); });
    var sb = boxes()[selected];
    select(sb && sb.state !== 'rejected' ? selected : nextUndecided(selected), true);
    say('Rejected ' + drop.length + ' duplicate box(es) in ' + d.groups.length + ' stack(s); the best box of each stays for you to decide ({undo} undoes).');
  }

  // {duplicate}: reject the selected box as a duplicate of the box it overlaps.
  function rejectDupSelected() {
    if (!boxes()[selected]) { say('No box selected: {next-box} selects one; {keep-best} clears every stack.'); return; }
    dups = dupGroups();
    if (dupPartner(selected) < 0) { say('Box ' + (selected + 1) + ' overlaps no other box of its object.'); return; }
    rejectWith(selected, 'duplicate');
  }

  // ---- repeats and spots: what this camera's earlier decisions and runs remember -------------
  // review-spots.js: the repeats history and the spots of each camera.
  var spotMemory = window.ReviewSpots.init({
    api: api, postJson: postJson, say: sayToo, refresh: refresh, current: current
  });
  var REPEAT_IOU = spotMemory.REPEAT_IOU, REPEAT_MIN = spotMemory.REPEAT_MIN;
  var ACCEPT_SPOT_IOU = spotMemory.ACCEPT_SPOT_IOU;
  var camOf = spotMemory.camOf, loadHistory = spotMemory.loadHistory, noteHistory = spotMemory.noteHistory;
  var repeatOf = spotMemory.repeatOf, forgetHistories = spotMemory.forgetHistories;
  var loadSpots = spotMemory.loadSpots, reloadSpots = spotMemory.reloadSpots, parkedSpot = spotMemory.parkedSpot;
  var parkedSince = spotMemory.parkedSince, forgetSpot = spotMemory.forgetSpot;
  var cameraMoved = spotMemory.cameraMoved;

  // {park}: a real object that stays put: accept it (unsaved, like {accept}) and remember the spot
  // (at once, so z undoes the accept only; the card's Forget this spot undoes the spot).
  function parkSelected() {
    var i = selected, b = boxes()[i];
    if (!cur || !b) { say('Select a box first: t marks the selected box as real and parked.'); return; }
    if (b.source === 'human') { say('A box you drew needs no spot: auto-label runs only look for their own boxes.'); return; }
    if (!canPark(b.label)) { say('Parked is for objects that stay put, not ' + b.label + ': people, animals and classes outside the vehicle and COCO lists never get a spot. {accept} accepts it.'); return; }
    var cam = camOf(cur.frame), label = b.label;
    postJson('/v1/review/spots/parked', { frame: cur.frame, label: label, bbox: b.bbox }).then(function (j) {
      reloadSpots(cam);
      // Right here: {park} moved on to the next box, and {undo} undoes the accept but not the spot.
      if (j.new) {
        var forget = button('Forget the spot of box ' + (i + 1), function () {
          if (msgHere) msgHere.btns = msgHere.btns.filter(function (b) { return b !== forget; });
          forgetSpot(j.spot);
        }, 'small secondary');
        sayToo('Parked spot of box ' + (i + 1) + ' saved: auto-label runs accept ' + label + ' here from now on. ', false, forget);
      } else sayToo('This spot was already marked parked, since ' + j.spot.from + '.');
    }).catch(function (e) { sayToo('Accepted, but the spot was not saved: ' + e.message, true); });
    setState(i, 'accepted');
  }

  // The pending boxes of this frame the history says to reject.
  function repeatRejects() {
    var out = [];
    boxes().forEach(function (b, i) {
      if (b.state !== 'pending' || isUnwanted(b)) return;
      var r = repeatOf(b);
      if (r && r.verdict === 'rejected') out.push({ i: i, reason: r.reason });
    });
    return out;
  }

  // "Reject all repeats on this frame" (one undo step).
  function rejectRepeats() {
    var rs = repeatRejects();
    if (!rs.length) { say('No pending box here sits where you rejected boxes before.'); return; }
    snapshot();
    rs.forEach(function (r) { markRejected(boxes()[r.i], r.reason); });
    select(nextUndecided(-1), true);
    say('Rejected ' + rs.length + ' box(es) where you rejected boxes of this camera before ({undo} undoes).');
  }

  // Box `i` (`b`) and this frame's pending boxes at its spot, all accepted or all rejected (one undo
  // step): how many others changed.
  function spotHere(i, b, accept) {
    var n = 0;
    snapshot();
    boxes().forEach(function (x, k) {
      var take = x.source !== 'human' && x.state === 'pending' &&
        (accept ? x.label === b.label && iou(x.bbox, b.bbox) >= ACCEPT_SPOT_IOU
          : sameObject(x.label, b.label) && iou(x.bbox, b.bbox) >= REPEAT_IOU);
      if (!take && k !== i) return;
      if (accept) { x.state = 'accepted'; x._checked = true; delete x.reject_reason; }
      else markRejected(x, b.reject_reason);
      if (k !== i) n++;
    });
    select(nextUndecided(-1), true);
    return n;
  }

  // "Reject / accept this spot on every unreviewed frame of the camera": counts first, asks, then
  // this frame's matching boxes change here (unsaved) and the server edits the other frames. This
  // frame first: a save before the answer holds the decision. The question and the outcome wait for
  // a save on its way; the question is about the frame it was asked on, never over another one.
  function spotEverywhere(i, accept) {
    var b = boxes()[i];
    if (!cur || !b || b.source === 'human') return;
    var cam = camOf(cur.frame), on = cur;
    var src = filtersForm.elements.source;
    var body = { camera: cam, label: b.label, bbox: b.bbox, width: cur.width, height: cur.height,
      skip_frame: cur.frame, dry_run: true };
    if (src && src.value) body.source = src.value;
    if (!accept && b.reject_reason) body.reject_reason = b.reject_reason;
    var url = accept ? '/v1/review/accept-spot' : '/v1/review/reject-spot';
    var verb = accept ? 'Accept' : 'Reject';
    say('Counting the frames...');
    var asked = postJson(url, body).then(function (j) { return lock.whenFree(function () { return j; }); });
    asked.then(function (j) {
      // Undone meanwhile, the box is another object: not the one that was judged; edited, it is not
      // what was counted. A Next on its way would take the decision with it.
      i = boxes().indexOf(b);
      if (cur !== on || i < 0 || coming || nextComing() || b.label !== body.label ||
          String(b.bbox) !== String(body.bbox) || (!accept && (b.reject_reason || '') !== (body.reject_reason || ''))) {
        sayToo(verb + ' this spot on all frames: stopped, the frame changed while the others were counted.');
        return null;
      }
      if (!j.boxes) {
        sayToo('No other unreviewed ' + cam + ' frame has a pending ' + b.label + ' box at this spot.');
        return null;
      }
      endDrag(true);   // the button may be let go over the question, unseen
      if (!window.confirm(verb + ' ' + j.boxes + ' pending ' + b.label + ' box(es) at this spot on ' + j.eligible +
        ' unreviewed ' + cam + ' frame(s)?' + (accept ? '' : (b.reject_reason ? ' Reason: ' + reasonText(b.reject_reason) + '.' : '')) +
        ' The frames stay unreviewed; this frame changes here (save it as usual).')) {
        sayToo('Nothing changed.');
        return null;
      }
      body.dry_run = false;
      var n = spotHere(i, b, accept);
      if (!msgHere) say(verb + 'ing on the other frames...' + (n ? ' ' + n + ' more changed here.' : ''));
      // The labels fetched ahead are from before the server wrote (a failure may have written too).
      var answered = postJson(url, body).finally(function () { prefetched = null; });
      return answered.then(function (r) {
        return lock.whenFree(function () {
          // Short: the panel's message line sits above the box list.
          sayToo(verb + 'ed ' + (r.boxes || 0) + ' ' + b.label + ' box(es) here on ' + (r.changed || 0) + ' ' + cam + ' frame(s)' +
            ((r.failed || []).length ? '; ' + r.failed.length + ' not changed' : '') + '.');
          return refreshCounts();
        });
      }, function (e) {
        return lock.whenFree(function () {
          sayToo('The other frames ' + (notStored(e) ? 'were not' : 'may not have been') + ' changed (' + e.message + ').', true);
        });
      });
    }).catch(function (e) { sayToo(e.message, true); });
  }

  // {accept}: accept the selected box (a drawn one is kept), then the next one.
  function acceptSelected() {
    var b = boxes()[selected];
    if (!b) { say('No box selected: {next-box} selects one, {accept-proposals} accepts every proposal.'); return; }
    setState(selected, b.source === 'human' ? 'added' : 'accepted');
  }

  // {reject}: reject the selected box (a drawn one is deleted), then the next one.
  function rejectSelected() {
    var b = boxes()[selected];
    if (!b) return;
    if (b.source === 'human') { removeBox(selected); var n = nextUndecided(-1); if (n >= 0) select(n, true); sayProgress(); return; }
    rejectWith(selected, null);
  }

  function relabel(i, label) {
    var b = boxes()[i];
    if (!b || b.label === label) return;
    snapshot();
    if (b.source !== 'human' && !b.model_label) b.model_label = b.label;
    b.label = label;
    b._relabelled = true;
    b._checked = true;
    endDismissal(b);
    if (b.source !== 'human') b.state = 'accepted';
    if (cur.labels.empty_confirmed) cur.labels.empty_confirmed = false;
    refresh();
    sayProgress();
  }

  // "It's a ..." (the decision bar, 1-0): relabel the box (accepting it), then the next box.
  function relabelNext(i, label) {
    var b = boxes()[i];
    if (!b) return;
    relabel(i, label);
    var next = nextUndecided(i);
    select(next >= 0 ? next : i, true);
    sayProgress();
  }

  function removeBox(i) {
    if (!boxes()[i]) return;
    snapshot();
    boxes().splice(i, 1);
    selected = -1;
    refresh();
  }

  // {accept-proposals}: accept the pending non-human boxes saving would accept anyway; hints stay
  // pending, and a box stacked on a better one is rejected as a duplicate instead (z undoes both).
  // What {accept-proposals} would accept (and the stacked duplicates it would reject), and what
  // {reject-rest} would reject: one rule for the action and for its buttons' disabled state.
  function proposalTodo(drop) {
    return boxes().filter(function (b, i) {
      return drop.indexOf(i) < 0 && b.state === 'pending' && b.source !== 'human' && !isUnwanted(b) && !isReview(b) && resolved(b) === 'accepted';
    });
  }
  function restTodo() {
    return boxes().filter(function (b) { return b.state === 'pending' && b.source !== 'human' && !isUnwanted(b); });
  }

  // Accept proposals and Reject the rest (the dock's and the one-column copies) are disabled while
  // they would do nothing; their keys still answer with why.
  function markBulkButtons(groups) {
    var acc = !!cur && (proposalTodo(pendingDupDrops(groups)).length > 0 || pendingDupDrops(groups).length > 0);
    var rej = !!cur && restTodo().length > 0;
    var set = function (sel, on, why) {
      Array.prototype.forEach.call(document.querySelectorAll(sel), function (b) {
        b.disabled = !on;
        if (on) b.removeAttribute('title'); else b.title = why;
      });
    };
    set('#rv-accept-all, .rv-flow-acts button[data-act="accept-all"]', acc, 'Nothing left to accept');
    set('#rv-reject-rest, .rv-flow-acts button[data-act="reject-rest"]', rej, 'Nothing left to reject');
  }

  function acceptProposals() {
    if (!cur) return;
    var drop = pendingDupDrops(dupGroups());
    var todo = proposalTodo(drop);
    var flagged = boxes().filter(function (b, i) { return drop.indexOf(i) < 0 && mustDecide(b); }).length;
    var left = flagged ? ' ' + flagged + ' flagged box(es) (marked ?) still need a decision.' : '';
    var hints = boxes().filter(function (b, i) { return drop.indexOf(i) < 0 && isHint(b) && !isUnwanted(b); }).length;
    if (!todo.length && !drop.length) {
      say((hints ? hints + ' hint box(es) stay pending (rejected on save unless you accept them); no other proposal.' : (flagged ? 'No proposal to accept.' : 'No pending proposal.')) + left);
      return;
    }
    snapshot();
    todo.forEach(function (b) { b.state = 'accepted'; });
    drop.forEach(function (k) { markDuplicate(boxes()[k]); });
    cur.labels.empty_confirmed = false;
    say('Accepted ' + todo.length + ' box(es)' +
      (drop.length ? '; rejected ' + drop.length + ' stacked duplicate(s) ({undo} undoes)' : '') +
      (hints ? '; ' + hints + ' hint box(es) stay pending (rejected on save unless you accept them).' : '.') + left);
    refresh();
  }

  // {accept-likely}: accept every likely box of the frame; the others stay pending, and a likely
  // box stacked on a better one is left for the save to reject as a duplicate. They stay to check:
  // a likely box is not a sure one, 23% were false on public sets (z undoes).
  function acceptLikely() {
    if (!cur) return;
    var drop = pendingDupDrops(dupGroups());
    var todo = boxes().filter(function (b, i) { return drop.indexOf(i) < 0 && isLikely(b); });
    if (!todo.length) { say('No likely box on this frame.'); return; }
    snapshot();
    todo.forEach(function (b) { b.state = 'accepted'; });
    cur.labels.empty_confirmed = false;
    select(nextUndecided(-1), true);
    var u = undecidedCount();
    say('Accepted ' + todo.length + ' likely box(es)' + (u ? '; ' + u + ' still undecided' : '') + ' ({undo} undoes).');
  }

  // {hidden}: show or put away this frame's dismissed boxes (view only: nothing changes until one
  // is decided).
  function toggleDismissed() {
    if (!cur) return;
    var n = dismissedCount();
    if (!n) { say('No hidden box on this frame.'); return; }
    dismissedOn = !dismissedOn;
    // Showing them clears the selection: the spotlight's veil would all but hide them.
    if (dismissedOn || (boxes()[selected] && isOff(boxes()[selected]))) selected = -1;
    if (boxes()[hoverIdx] && isOff(boxes()[hoverIdx])) hoverIdx = -1;
    refresh();
    say(dismissedOn ? n + ' hidden box(es) shown, dashed: click one, then {accept} accepts it, {reject} rejects it; {hidden} puts them away.' : 'Hidden boxes put away.');
  }

  // {reject-rest}: reject every box still undecided, for "the real ones are done, the rest are
  // wrong".
  // Counts for the repeats history and spot memory like a rejection by hand (z undoes).
  function rejectRest() {
    if (!cur) return;
    var todo = restTodo();
    if (!todo.length) { say('No undecided box.'); return; }
    snapshot();
    todo.forEach(function (b) { markRejected(b); b.reason = 'rest_rejected'; });
    say('Rejected ' + todo.length + ' undecided box(es) ({undo} undoes).');
    refresh();
  }

  function confirmEmpty(on) {
    if (!cur) return;
    snapshot();
    if (on) {
      emptyBackup = { frame: cur.frame, boxes: JSON.stringify(boxes()) };
      cur.labels.empty_confirmed = true;
      cur.labels.boxes = boxes().filter(function (b) { return b.source !== 'human'; });
      boxes().forEach(function (b) { b.state = 'rejected'; b._checked = true; });
      selected = -1;
    } else {
      cur.labels.empty_confirmed = false;
      if (emptyBackup && emptyBackup.frame === cur.frame) {
        cur.labels.boxes = JSON.parse(emptyBackup.boxes);
        emptyBackup = null;
        if (selected >= boxes().length) selected = -1;
      }
    }
    refresh();
  }

  function doUndo() {
    if (!cur || !undo.length) return;
    endDrag();   // as in setState
    // The selection goes back with the boxes: to the box the undone step changed.
    var u = JSON.parse(undo.pop());
    var wasBox = boxes()[selected];
    cur.labels = u.labels;
    dirty = true;   // also after a save that left the frame on screen (the next one did not load)
    lastNudge = null;
    // A suggestion answered in the undone step is back: the view frames it again.
    dups = dupGroups();
    suggestions = liveSuggestions();
    refineCur = currentRefine();
    // The boxes are new objects: the selection stays on the same box when the restored one is
    // where the selected one was (a nudge, a resize, a relabel undone keep the view); a box
    // restored at an index another box had taken is another box (the view follows it).
    var back = boxes()[u.selected];
    select(u.selected, true, !!(wasBox && back && selected === u.selected && iou(wasBox.bbox, back.bbox) >= 0.5));
    sayProgress();
  }

  function pickClass(n) {
    var c = visible()[n];
    if (c == null) return;
    if (selected >= 0) relabelNext(selected, c);
    else { classSel.value = c; say('New boxes: ' + c); }
  }

  // The first geometric edit of a model / auto box keeps its original box and accepts it.
  function markEdited(b) {
    b._checked = true;
    endDismissal(b);
    if (b.source !== 'human') {
      if (!b.orig_bbox) b.orig_bbox = b.bbox.slice();
      b.state = 'accepted';
    }
    cur.labels.empty_confirmed = false;
  }

  function moveBox(b, orig, dx, dy) {
    var W = FW, H = FH;
    var w = orig[2] - orig[0], h = orig[3] - orig[1];
    var x0 = clamp(orig[0] + dx, 0, Math.max(0, W - w)), y0 = clamp(orig[1] + dy, 0, Math.max(0, H - h));
    b.bbox = [x0, y0, x0 + w, y0 + h];
  }

  function resizeBox(b, orig, handle, dx, dy) {
    var W = FW, H = FH;
    var x0 = orig[0], y0 = orig[1], x1 = orig[2], y1 = orig[3];
    if (handle.indexOf('w') >= 0) x0 = clamp(Math.min(orig[0] + dx, x1 - MIN_BOX), 0, W);
    if (handle.indexOf('e') >= 0) x1 = clamp(Math.max(orig[2] + dx, x0 + MIN_BOX), 0, W);
    if (handle.indexOf('n') >= 0) y0 = clamp(Math.min(orig[1] + dy, y1 - MIN_BOX), 0, H);
    if (handle.indexOf('s') >= 0) y1 = clamp(Math.max(orig[3] + dy, y0 + MIN_BOX), 0, H);
    b.bbox = [x0, y0, x1, y1];
  }

  // Arrow keys: 1 px (Shift: 10 px) in frame pixels; a run of nudges is one undo step.
  function nudge(dx, dy) {
    var b = boxes()[selected];
    if (!b) return false;
    var now = Date.now();
    if (!(lastNudge && lastNudge.i === selected && now - lastNudge.t < 1000)) snapshot();
    else dirty = true;
    lastNudge = { i: selected, t: now };
    markEdited(b);
    moveBox(b, b.bbox.slice(), dx, dy);
    b.bbox = b.bbox.map(round1);
    refresh();
    return true;
  }

  // ---- canvas input -------------------------------------------------------------------------
  //
  // pointerdown starts a gesture:
  //   middle / right button, or Space + left: `pan` (drag moves the view);
  //   left on an edge or corner of the selected box (a mouse; a finger: on a handle): `resize`;
  //   inside the selected box: `move`; left elsewhere: `draw`.
  // A gesture whose pointer moves less than CLICK_CSS is a click on pointerup (select the
  // smallest box under the point; a click on an edge or handle keeps the selection). A move /
  // resize takes one undo snapshot when it starts moving; another edit or a key ends it (endDrag).

  // The pointer's canvas point: frame pixels at zoom 1 (the buffer's own size does not matter).
  function canvasPoint(ev) {
    var r = canvas.getBoundingClientRect();
    return [(ev.clientX - r.left) * FW / (r.width || 1), (ev.clientY - r.top) * FH / (r.height || 1)];
  }

  function framePoint(ev) {
    var c = canvasPoint(ev);
    var x = c[0] / view.z + view.ox, y = c[1] / view.z + view.oy;
    return [clamp(x, 0, FW), clamp(y, 0, FH)];
  }

  // What a press at the frame point `p` grabs of the selected box: 'n', 'se', ... or null. A mouse
  // or a pen takes any edge or corner (ReviewTouch.edgeAt): GRAB_CSS outside it, and inside it up
  // to a third of the shorter side, so a small box keeps a middle to move it by. A finger takes
  // the handles (handlePoints): across, `r` either side of the handle's point; outward, the drawn
  // square (handleOut from the point, draw) with `r` of slack around it; inward, `r` but never past
  // a third of the shorter side, so the middle third of a box stays a move.
  function handleAt(p) {
    var b = boxes()[selected];
    if (!b) return null;
    var k = cssScale() / view.z;   // one CSS px in frame px
    var side = boxSideCss(b.bbox);
    if (!touchUi.matches) {
      return window.ReviewTouch.edgeAt(b.bbox, p, GRAB_CSS * k, Math.min(GRAB_CSS, side / 3) * k);
    }
    var hs = handleCss(b.bbox);
    var r = Math.max(hs + 2, Math.min(12, side / 3));
    var out = (HANDLE_OUT_CSS + hs + r) * k, inner = Math.min(r, side / 3) * k, across = r * k;
    // Whether `d` (frame px from the point) lies in the handle's band on an axis whose outward
    // direction is `u` (-1, 1; 0: across).
    function inBand(d, u) { return u ? d * u <= out && d * u >= -inner : Math.abs(d) <= across; }
    var hit = null;
    handlePoints(b.bbox).forEach(function (h) {
      if (!hit && inBand(p[0] - h[1], handleDx(h[0])) && inBand(p[1] - h[2], handleDy(h[0]))) hit = h[0];
    });
    return hit;
  }

  function insideSelected(p) {
    var b = boxes()[selected];
    return !!b && p[0] >= b.bbox[0] && p[0] <= b.bbox[2] && p[1] >= b.bbox[1] && p[1] <= b.bbox[3];
  }

  var HANDLE_CURSOR = { nw: 'nwse', se: 'nwse', ne: 'nesw', sw: 'nesw', n: 'ns', s: 'ns', e: 'ew', w: 'ew' };

  function setCursor(name) {
    if (canvas.getAttribute('data-cursor') !== name) canvas.setAttribute('data-cursor', name);
  }

  // The smallest shown box under the frame point `p`, else -1.
  function boxAt(p) {
    var best = -1, area = Infinity;
    if (hideBoxes) return -1;
    boxes().forEach(function (bx, i) {
      var a = (bx.bbox[2] - bx.bbox[0]) * (bx.bbox[3] - bx.bbox[1]);
      if (isShown(bx) && !isUnwanted(bx) && p[0] >= bx.bbox[0] && p[0] <= bx.bbox[2] && p[1] >= bx.bbox[1] && p[1] <= bx.bbox[3] && a < area) {
        best = i; area = a;
      }
    });
    return best;
  }

  // The shown box whose edge is nearest to the frame point `p`, within `reach` frame pixels, else -1.
  function boxNear(p, reach) {
    var best = -1, bestD = reach;
    if (hideBoxes) return -1;
    boxes().forEach(function (b, i) {
      if (!isShown(b)) return;
      var dx = Math.max(b.bbox[0] - p[0], 0, p[0] - b.bbox[2]), dy = Math.max(b.bbox[1] - p[1], 0, p[1] - b.bbox[3]);
      var d = Math.sqrt(dx * dx + dy * dy);
      if (d <= bestD) { best = i; bestD = d; }
    });
    return best;
  }

  // The hovered box shows its tag in full (also dimmed or checked ones); the selected box's edge
  // under the mouse (`edge`, a mouse only) is lit. Drawn again only when either changes.
  function setHover(i, edge) {
    edge = edge || null;
    if (i === hoverIdx && edge === hoverEdge) return;
    hoverIdx = i;
    hoverEdge = edge;
    draw();
  }

  function hoverCursor(ev) {
    if (gesture) return;
    if (spaceDown) { setCursor('grab'); return; }
    if (!cur || hideBoxes || !ev) { setCursor('crosshair'); return; }
    var p = framePoint(ev);
    var h = handleAt(p);
    setHover(boxAt(p), touchUi.matches ? null : h);
    if (h) setCursor(HANDLE_CURSOR[h]);
    else if (insideSelected(p)) setCursor('move');
    else setCursor('crosshair');
  }

  var lastPointer = null;
  var T = window.ReviewTouch;

  // A move / resize that already took its undo snapshot is undone exactly: the snapshot it pushed
  // goes back into the frame (box, `orig_bbox`, state, empty flag as before the gesture) and off
  // the undo list, and the frame is as dirty as it was. A draw is dropped; a pan keeps its view.
  function abortGesture() {
    var g = gesture;
    gesture = null;
    if (!g || !g.snapped || !undo.length) return;
    var u = JSON.parse(undo.pop());
    cur.labels = u.labels;
    selected = (u.selected >= 0 && u.selected < boxes().length) ? u.selected : -1;
    dirty = g.wasDirty;
    renderSide();
  }

  // Two fingers down: whatever the first one was doing stops, the view follows both from here.
  function startPinch(a, b) {
    abortGesture();
    gesture = {
      mode: 'pinch', a: a, b: b,
      start: { a: fingers[a], b: fingers[b], view: { z: view.z, ox: view.ox, oy: view.oy } }
    };
    draw();
  }

  function applyPinch() {
    var g = gesture;
    var v = T.pinch(g.start, { a: fingers[g.a], b: fingers[g.b] }, { min: 1, max: MAX_ZOOM });
    var z0 = view.z, ox0 = view.ox, oy0 = view.oy;
    view.z = v.z; view.ox = v.ox; view.oy = v.oy;
    clampView();
    // Two fingers down that do not move the view leave it as it was (custom or not).
    if (view.z !== z0 || view.ox !== ox0 || view.oy !== oy0) byHand();
    draw();
  }

  // A pinch's finger lifted (or cancelled): the pinch ends, the fingers still down do nothing
  // until they lift, so the view never jumps to one finger's position.
  function fingerLifted() {
    gesture = Object.keys(fingers).length ? { mode: 'rest' } : null;
    draw();
  }

  // ---- Draw / Redraw by taps (touch UI; any pointer once turned on) ----

  var drawBtn = $('rv-draw');
  var redrawBtn = $('rv-redraw');
  var viewMenu = $('rv-view-menu');

  function cancelTaps(note) {
    if (!taps) return;
    var was = taps.kind;
    taps = null;
    if (note) say(was === 'redraw' ? 'Redraw cancelled.' : 'First corner cleared.');
    draw();
  }

  function setDrawMode(on) {
    drawMode = !!on;
    if (taps && taps.kind === 'draw') taps = null;
    say(drawMode ? 'Draw: drag, or tap two corners.' : 'Draw off: a finger selects, and pans a zoomed frame.');
    draw();
  }

  // Redraw: the next two taps are the selected box's corners.
  function startRedraw() {
    var b = boxes()[selected];
    if (!b) { say('No box selected: {next-box} selects one.'); return; }
    if (taps && taps.kind === 'redraw') { cancelTaps(true); return; }
    taps = { kind: 'redraw', idx: selected, first: null };
    say('Redraw box ' + (selected + 1) + ': tap one corner of the object, then the opposite one.');
    draw();
  }

  // A tap while Draw or Redraw waits for corners.
  function tapCorner(p) {
    if (!taps) taps = { kind: 'draw', first: null };
    if (!taps.first) {
      taps.first = p;
      say('First corner set: tap the opposite corner' + (taps.kind === 'redraw' ? ' of box ' + (taps.idx + 1) : '') + '.');
      draw();
      return;
    }
    var r = T.twoTapRect(taps.first, p, MIN_BOX);
    if (!r) {
      taps.first = p;
      say('Too close to the first corner: this tap is the first corner now; tap the opposite one.');
      draw();
      return;
    }
    var t = taps;
    taps = null;
    if (t.kind === 'redraw') {
      var b = boxes()[t.idx];
      if (!b) { draw(); return; }
      // As a drag resize: one undo step, a model / auto box keeps its original and is accepted.
      snapshot();
      markEdited(b);
      b.bbox = r.map(round1);
      lastNudge = null;
      selected = t.idx;
      refresh();
      say('Box ' + (t.idx + 1) + ' redrawn ({undo} undoes).');
      return;
    }
    addDrawn(r);
    refresh();
    say(drawnLine() + ' Tap two more corners for another.');
  }

  // What a new box became: its class is the "Class for new boxes" choice, easy to miss, so the
  // line names it and how to change it.
  function drawnLine() {
    var b = boxes()[selected];
    return 'Box ' + (selected + 1) + ' drawn as ' + (b ? b.label : 'object') +
      ' ({class} or It\'s a\u2026 changes its class; {undo} undoes).';
  }

  // A drawn box (a drag or two taps), selected.
  function addDrawn(r) {
    snapshot();
    boxes().push({
      label: classSel.value || classes[0] || 'object',
      bbox: r.map(round1),
      source: 'human', state: 'added', _checked: true
    });
    cur.labels.empty_confirmed = false;
    selected = boxes().length - 1;
  }

  canvas.addEventListener('pointerdown', function (ev) {
    if (!cur) return;
    canvas.focus({ preventScroll: true });
    var finger = ev.pointerType === 'touch';
    if (finger) {
      // No gesture: no finger is down (a lift the page missed is forgotten here).
      if (!gesture) fingers = {};
      fingers[ev.pointerId] = canvasPoint(ev);
      // A third finger is ignored; a second one starts a pinch (also after a pinch, from `rest`).
      if (gesture && gesture.mode === 'pinch') return;
      var ids = Object.keys(fingers);
      if (ids.length >= 2) {
        canvas.setPointerCapture(ev.pointerId);
        startPinch(Number(ids[0]), Number(ids[1]));
        return;
      }
    }
    if (ev.button === 1 || ev.button === 2 || (ev.button === 0 && spaceDown)) {
      ev.preventDefault();
      gesture = { mode: 'pan', id: ev.pointerId, cx: ev.clientX, cy: ev.clientY, ox: view.ox, oy: view.oy, moved: false };
      canvas.setPointerCapture(ev.pointerId);
      setCursor('grabbing');
      return;
    }
    if (ev.button !== 0) return;
    var p = framePoint(ev);
    var g = { mode: 'draw', id: ev.pointerId, cx: ev.clientX, cy: ev.clientY, x0: p[0], y0: p[1], x1: p[0], y1: p[1], moved: false };
    g.finger = finger;
    var onHandle = null, inside = false;
    if (!hideBoxes && selected >= 0) {
      onHandle = handleAt(p);
      inside = !onHandle && insideSelected(p);
    }
    if (taps && taps.kind === 'redraw') {
      // Redraw waits for two taps; a drag in between pans a zoomed frame.
      g.tap = true;
      g.mode = view.z > 1 ? 'pan' : 'none';
    } else {
      // A mouse or a pen draws on empty frame as always; a finger only with Draw on
      // (ReviewTouch.touchIntent holds the rules).
      g.mode = T.touchIntent({ drawMode: drawMode || !finger, zoomed: view.z > 1, onHandle: !!onHandle, insideSelected: inside });
      g.tap = drawMode;
    }
    if (g.mode === 'resize') g.handle = onHandle;
    if (g.mode === 'move' || g.mode === 'resize') { g.idx = selected; g.orig = boxes()[selected].bbox.slice(); }
    if (g.mode === 'pan') { g.ox = view.ox; g.oy = view.oy; }
    gesture = g;
    canvas.setPointerCapture(ev.pointerId);
  });

  canvas.addEventListener('pointermove', function (ev) {
    lastPointer = ev;
    if (ev.pointerType === 'touch' && fingers[ev.pointerId]) fingers[ev.pointerId] = canvasPoint(ev);
    var g = gesture;
    if (!g) { hoverCursor(ev); return; }
    if (g.mode === 'pinch') {
      if (ev.pointerId === g.a || ev.pointerId === g.b) applyPinch();
      return;
    }
    if (g.mode === 'rest' || ev.pointerId !== g.id) return;
    if (!g.moved) {
      var still = g.finger ? TAP_CSS : CLICK_CSS;
      if (Math.abs(ev.clientX - g.cx) > still || Math.abs(ev.clientY - g.cy) > still) {
        g.moved = true;
        if ((g.mode === 'move' || g.mode === 'resize') && boxes()[g.idx]) {
          g.wasDirty = dirty;
          g.snapped = true;
          pushUndo();
          lastNudge = null;
          markEdited(boxes()[g.idx]);
        }
      }
      if (!g.moved) return;
    }
    if (g.mode === 'none') return;
    if (g.mode === 'pan') {
      var k = cssScale() / view.z;
      view.ox = g.ox - (ev.clientX - g.cx) * k;
      view.oy = g.oy - (ev.clientY - g.cy) * k;
      // The whole frame has nothing to pan: no custom view from it.
      clampView();
      if (view.z > 1) byHand();
      draw();
      return;
    }
    var p = framePoint(ev);
    g.x1 = p[0]; g.y1 = p[1];
    var b = boxes()[g.idx];
    if (g.mode === 'move' && b) moveBox(b, g.orig, g.x1 - g.x0, g.y1 - g.y0);
    else if (g.mode === 'resize' && b) resizeBox(b, g.orig, g.handle, g.x1 - g.x0, g.y1 - g.y0);
    draw();
  });

  canvas.addEventListener('pointerup', function (ev) {
    if (ev.pointerType === 'touch') delete fingers[ev.pointerId];
    var g = gesture;
    if (!g) return;
    if (g.mode === 'pinch' || g.mode === 'rest') {
      if (g.mode === 'rest' || ev.pointerId === g.a || ev.pointerId === g.b || !Object.keys(fingers).length) fingerLifted();
      return;
    }
    if (ev.pointerId !== g.id) return;
    gesture = null;
    // Draw / Redraw: a tap is a corner.
    if (g.tap && !g.moved) { tapCorner([g.x0, g.y0]); return; }
    // A finger's tap where it would pan still selects (below).
    if (g.mode === 'pan' && (g.moved || !g.finger)) { hoverCursor(ev); draw(); return; }
    if (g.mode === 'none' && g.moved) { draw(); return; }
    if (g.moved) {
      var drawn = false;
      if (g.mode === 'draw') {
        var r = norm(g);
        if (r[2] - r[0] >= MIN_BOX && r[3] - r[1] >= MIN_BOX) {
          addDrawn(r);
          drawn = true;
          // A drag-drawn box replaces a first corner tapped before it.
          if (taps && taps.kind === 'draw') taps = null;
        }
      } else {
        var b = boxes()[g.idx];
        if (b) b.bbox = b.bbox.map(round1);
      }
      lastNudge = null;
      refresh();
      if (drawn) say(drawnLine());
      hoverCursor(ev);
      return;
    }
    if (g.mode === 'resize') { draw(); return; }
    // A click: the smallest box under the point (a finger: else the nearest box close by).
    var hit = boxAt([g.x0, g.y0]);
    if (hit < 0 && g.finger) hit = boxNear([g.x0, g.y0], TAP_NEAR_CSS * cssScale() / view.z);
    select(hit);
    hoverCursor(ev);
  });

  canvas.addEventListener('pointercancel', function (ev) {
    if (ev.pointerType === 'touch') delete fingers[ev.pointerId];
    var g = gesture;
    if (g && (g.mode === 'pinch' || g.mode === 'rest')) { fingerLifted(); return; }
    if (g && ev.pointerId !== g.id) return;
    gesture = null;
    // A cancelled move / resize keeps what it did (it is one undo step).
    if (g && g.moved && g.mode !== 'draw' && g.mode !== 'pan' && g.mode !== 'none') refresh(); else draw();
  });
  // A finger starting at the screen's left or right edge would swipe the browser back or forward
  // (the frame's `touch-action: none` does not stop that in Safari): those touches stay the page's.
  // Pointer events have already fired by then, so the gesture above still runs.
  canvas.addEventListener('touchstart', function (ev) {
    var t = ev.touches && ev.touches[ev.touches.length - 1];
    if (t && (t.clientX < 24 || t.clientX > window.innerWidth - 24)) ev.preventDefault();
  }, { passive: false });
  canvas.addEventListener('pointerenter', function () { overCanvas = true; });
  canvas.addEventListener('pointerleave', function () { overCanvas = false; if (!gesture) setHover(-1); });
  canvas.addEventListener('contextmenu', function (ev) { ev.preventDefault(); });
  canvas.addEventListener('mousedown', function (ev) { if (ev.button === 1) ev.preventDefault(); });
  canvas.addEventListener('auxclick', function (ev) { ev.preventDefault(); });
  canvas.addEventListener('wheel', function (ev) {
    // The wheel over the frame is its zoom, never the page's scroll (not even at the whole frame).
    ev.preventDefault();
    if (!cur) return;
    var factor = wheelFactor(ev);
    if (factor === 1 || (view.z <= 1 && factor < 1)) return;
    var c = canvasPoint(ev);
    zoomAt(c[0], c[1], factor);
    // The box and edge under the pointer after the zoom (tag, lit edge, cursor).
    hoverCursor(ev);
  }, { passive: false });
  if (fitBtn) fitBtn.addEventListener('click', function () { fit(); canvas.focus({ preventScroll: true }); });
  if (zoomBoxBtn) {
    zoomBoxBtn.addEventListener('click', function () {
      if (zoomBoxFits()) chooseFit(); else chooseZoom();
      canvas.focus({ preventScroll: true });
    });
  }
  // The tool row's - and + (a mouse; the View menu has them too): about the frame's middle.
  [[zoomOutBtn, 1 / 1.5], [zoomInBtn, 1.5]].forEach(function (z) {
    if (z[0]) z[0].addEventListener('click', function () { zoomCentre(z[1]); canvas.focus({ preventScroll: true }); });
  });
  if (drawBtn) drawBtn.addEventListener('click', function () { setDrawMode(!drawMode); });
  if (redrawBtn) redrawBtn.addEventListener('click', startRedraw);

  // ---- the View menu (touch UI): what the wheel and the view keys do ----

  // {labels}, {spotlight}, held {hide}: one function each for the key and the menu.
  function toggleTags() { showTags = !showTags; draw(); }
  function toggleSpotlight() {
    spotlight = !spotlight;
    setPref('spotlight', spotlight);
    say(spotlight ? 'Spotlight on: the selected box stands out.' : 'Spotlight off: every box at full strength.');
    draw();
  }
  function zoomCentre(factor) {
    if (!cur || (factor < 1 && view.z <= 1)) return;
    zoomAt(FW / 2, FH / 2, factor);
  }
  var VIEW_ACTIONS = {
    'zoom-in': function () { zoomCentre(1.5); },
    'zoom-out': function () { zoomCentre(1 / 1.5); },
    fit: chooseFit,
    'ov-layout': function () { toggleOvLayout(); },
    image: cycleImg,
    hide: function () { hideBoxes = !hideBoxes; draw(); },
    labels: toggleTags,
    spotlight: toggleSpotlight,
    reset: function () { setImgView('auto', 0, 0); },
    // One column: the sheet covers View, so it closes here (a tap elsewhere would land on the frame).
    done: function () { if (viewMenu) viewMenu.open = false; }
  };
  // What each View item's key is (its title with a mouse).
  var VIEW_KEYS = {
    'zoom-in': 'Or the wheel, where the pointer is',
    'zoom-out': 'Or the wheel, where the pointer is',
    fit: '{zoom-fit} (again: zoom to the selected box)',
    'ov-layout': '{overview}',
    hide: 'Until clicked again; hold {hide} to hide them for a moment',
    labels: '{labels}',
    spotlight: '{spotlight}',
    image: '{image} cycles auto / off / bright / bright + equalised',
    reset: '{image-reset} (auto, brightness and contrast 0)'
  };
  Object.keys(VIEW_KEYS).forEach(function (k) { VIEW_KEYS[k] = K.fill(VIEW_KEYS[k]); });
  if (viewMenu) {
    viewMenu.addEventListener('click', function (ev) {
      var btn = ev.target.closest && ev.target.closest('button[data-view]');
      var act = btn && VIEW_ACTIONS[btn.getAttribute('data-view')];
      if (act) act();
    });
    // Open, it closes on a tap anywhere else, and on Esc.
    document.addEventListener('pointerdown', function (ev) {
      if (viewMenu.open && !viewMenu.contains(ev.target)) viewMenu.open = false;
    });
    viewMenu.addEventListener('keydown', function (ev) {
      if (ev.key === 'Escape' && viewMenu.open) { viewMenu.open = false; viewMenu.querySelector('summary').focus(); ev.stopPropagation(); }
    });
  }

  // The touch controls show on the touch UI only, with their state; the wording that names keys,
  // the wheel or a hover follows it too.
  var canvasLabel = canvas.getAttribute('aria-label') || '';
  var viewBtns = null;   // the View menu's items (fixed once the page is built)
  function touchViewUi() {
    var on = touchUi.matches;
    // The touch UI's slots (Draw, Redraw; the image setting goes in View): style.css by `rv-touch`.
    setClass(root, 'rv-touch', on);
    if (drawBtn) {
      setHidden(drawBtn, !on);
      setAttr(drawBtn, 'aria-pressed', drawMode ? 'true' : 'false');
    }
    if (redrawBtn) {
      // Its slot stays while no box is selected: shown and hidden in place.
      setHidden(redrawBtn, !on);
      setClass(redrawBtn, 'rv-off', !boxes()[selected]);
      setAttr(redrawBtn, 'aria-pressed', taps && taps.kind === 'redraw' ? 'true' : 'false');
    }
    if (viewMenu) {
      // Every layout: with a mouse it holds what the view keys do, for whoever does not know them.
      setHidden(viewMenu, false);
      if (!viewBtns) viewBtns = viewMenu.querySelectorAll('button[data-view]');
      for (var i = 0; i < viewBtns.length; i++) {
        var b = viewBtns[i], k = b.getAttribute('data-view');
        if (k === 'hide') setAttr(b, 'aria-pressed', hideBoxes ? 'true' : 'false');
        else if (k === 'labels') setAttr(b, 'aria-pressed', showTags ? 'true' : 'false');
        else if (k === 'spotlight') setAttr(b, 'aria-pressed', spotlight ? 'true' : 'false');
        else if (k === 'image') setText(b, imgLabel());
        else if (k === 'ov-layout') setText(b, ovLayoutLabel());
        // With a mouse each item names its key (the touch UI has none to name).
        setTitle(b, on || !VIEW_KEYS ? '' : (VIEW_KEYS[k] || ''));
      }
      setTitle(brightIn, on ? '' : K.fill('{darker} and {brighter} (view only)'));
      setTitle(contrastIn, on ? '' : K.fill('{flatter} and {steeper} (Shift+[ and ]; view only)'));
    }
  }
  function touchWords() {
    var on = touchUi.matches;
    canvas.setAttribute('aria-label', on
      ? 'The frame with its boxes. Tap a box to select it, drag its handles to resize it, drag inside it to move it; pinch to zoom, drag a zoomed frame to pan; turn on Draw to draw a new box (drag, or tap two corners).'
      : canvasLabel);
  }
  function touchUiChanged() {
    // Off the touch UI the toggles have no button: they go off.
    if (!touchUi.matches) { drawMode = false; taps = null; }
    hoverEdge = null;
    if (viewMenu) viewMenu.open = false;
    // The overview goes where this layout has it.
    placeLayout();
    // Each layout keeps its own Zoom to box / Fit choice (after the quarter look, if one is on).
    if (quarter >= 0) quarterFollow = followPref(); else view.follow = followPref();
    touchWords();
    placeAcceptAll();
    if (cur) refresh(); else touchViewUi();
  }
  [touchUi, oneColumn].forEach(function (m) {
    if (m.addEventListener) m.addEventListener('change', touchUiChanged);
    else if (m.addListener) m.addListener(touchUiChanged);
  });
  touchWords();
  touchViewUi();

  // "Accept proposals" ({accept-proposals}) keeps its cell in the Save row on every layout: on one
  // column the dock shows "Accept likely" beside it when the frame has likely boxes (the row has
  // one more cell, the dock the same height), so nothing moves when they come or go.
  var acceptAllBtn = $('rv-accept-all');
  var moreRow = document.querySelector('.rv-actions-more');
  function placeAcceptAll() {
    if (!acceptAllBtn || !likelyBar || !moreRow) return;
    if (acceptAllBtn.parentNode === moreRow) likelyBar.parentNode.insertBefore(acceptAllBtn, likelyBar.nextSibling);
  }

  // One column while the dock holds the answers: Save & next in the fifth cell of the row of Back /
  // Skip / Next / Undo, Accept proposals and Reject the rest under the card. These are copies of the
  // dock's buttons (style.css shows them in that mode only, hidden in place otherwise): the dock's own
  // never move from one container to another, so nothing on the screen jumps when the mode changes.
  var copies = root.querySelectorAll('.rv-nav-save, .rv-flow-acts button');
  Array.prototype.forEach.call(copies, function (b) {
    b.addEventListener('click', function () {
      var act = b.getAttribute('data-act');
      if (act === 'save') save('reviewed');
      else if (act === 'accept-all') acceptProposals();
      else if (act === 'reject-rest') rejectRest();
    });
  });
  // They are answers to the screen as it is (`aria-hidden` while hidden, focusable while shown).
  function placeSave(inBar) {
    if (!copies) return;
    var on = oneColumn.matches && inBar;
    Array.prototype.forEach.call(copies, function (b) {
      if (on) { b.removeAttribute('aria-hidden'); b.removeAttribute('tabindex'); } else { b.setAttribute('aria-hidden', 'true'); b.tabIndex = -1; }
      var p = b.parentNode;
      if (p.classList.contains('rv-flow-acts')) { if (on) p.removeAttribute('aria-hidden'); else p.setAttribute('aria-hidden', 'true'); }
    });
  }

  // The frame box's size before the first frame comes (one column): nothing moves when it does.
  sizeStage();

  // ---- the side panel's width (two columns; review-panel-width.js) ----
  window.ReviewPanelWidth.init({
    $: $, grid: grid, prefText: prefText, setPrefText: setPrefText, setAttr: setAttr, oneColumn: oneColumn
  });

  // ---- where the overview goes (two columns) ----
  // The DOM is the phone layout's (style.css orders it there), so two columns move the overview and
  // one column puts it back where the page had it: into the slot at the side panel's top (`side`,
  // the default) or over a corner of the frame (`corner`, placeOverview). {overview}, View's item
  // and Panel options switch; kept per viewer (`ov-layout`). The HUD stays over the frame in every
  // layout.
  var homeOf = function (node) { return node ? { parent: node.parentNode, next: node.nextSibling } : null; };
  var ovHome = homeOf(overview);
  var ovLayoutBtn = $('rv-ov-layout');

  // What a click on the switch does (one column: show or hide the overview over the frame).
  function ovLayoutLabel() {
    if (oneColumn.matches) return ovNarrow ? 'Hide the overview' : 'Show the overview';
    return ovLayout === 'side' ? 'Overview in a corner' : 'Overview in the panel';
  }

  function goHome(node, home) {
    if (!node || !home || !home.parent) return;
    var next = home.next && home.next.parentNode === home.parent ? home.next : null;
    if (node.parentNode !== home.parent || node.nextSibling !== next) home.parent.insertBefore(node, next);
  }

  function placeLayout() {
    var two = !oneColumn.matches && !!sideTop;
    var inSide = two && ovLayout === 'side' && !!ovSlot;
    var wasIn = overview.parentNode;
    if (inSide) { if (overview.parentNode !== ovSlot) ovSlot.appendChild(overview); }
    else goHome(overview, ovHome);
    // A drag of the overview does not survive its move.
    if (overview.parentNode !== wasIn) endOvDrag();
    if (ovLayoutBtn && ovLayoutBtn.textContent !== ovLayoutLabel()) ovLayoutBtn.textContent = ovLayoutLabel();
  }

  // {overview}: the overview in the side panel or in a corner of the frame (two columns); one
  // column: shown over the frame or not (off by default: the frame first), kept per viewer.
  function toggleOvLayout() {
    if (oneColumn.matches) {
      ovNarrow = !ovNarrow;
      setPref('ov-narrow', ovNarrow);
      placeLayout();
      sizeStage();
      touchViewUi();
      say(ovNarrow ? 'Overview shown over the frame while zoomed.' : 'Overview hidden: the frame first.');
      draw();
      return;
    }
    ovLayout = ovLayout === 'side' ? 'corner' : 'side';
    setPrefText('ov-layout', ovLayout);
    placeLayout();
    say(ovLayout === 'side' ? 'Overview in the side panel ({overview} moves it to a corner of the frame).' : 'Overview in a corner of the frame ({overview} moves it to the side panel).');
    draw();
  }
  if (ovLayoutBtn) ovLayoutBtn.addEventListener('click', function () { toggleOvLayout(); canvas.focus({ preventScroll: true }); });
  placeLayout();

  // ---- size changes ----
  // One ResizeObserver for the frame's canvas and the overview: a new size (the window, the panel's
  // width, the layout, browser zoom; on the canvas the device pixel size too, so a move to a screen
  // of another devicePixelRatio counts) draws again once, on the next animation frame, where
  // draw() sizes the buffers (syncBuffer). The canvas's height alone is the buffer's own doing
  // (its ratio) and draws nothing. A media query on the current devicePixelRatio (made again when
  // it changes) covers browsers without device pixel sizes.
  var drawQueued = false;
  function queuedDraw() { drawQueued = false; draw(); }
  function queueDraw() {
    if (drawQueued) return;
    drawQueued = true;
    window.requestAnimationFrame(queuedDraw);
  }
  var seenSize = { cw: -1, dw: -1, ow: -1, oh: -1 };
  if (window.ResizeObserver) {
    var sizes = new window.ResizeObserver(function (entries) {
      var again = false;
      for (var i = 0; i < entries.length; i++) {
        var e = entries[i], r = e.contentRect;
        if (e.target === canvas) {
          var dp = e.devicePixelContentBoxSize && e.devicePixelContentBoxSize[0];
          var dw = dp ? dp.inlineSize : 0;
          if (dp) { devPx.w = dw; devPx.css = r.width; devPx.dpr = window.devicePixelRatio || 1; }
          if (r.width !== seenSize.cw || dw !== seenSize.dw) { seenSize.cw = r.width; seenSize.dw = dw; again = true; }
        } else if (r.width !== seenSize.ow || r.height !== seenSize.oh) {
          seenSize.ow = r.width; seenSize.oh = r.height; again = true;
        }
      }
      if (again) queueDraw();
    });
    try { sizes.observe(canvas, { box: 'device-pixel-content-box' }); } catch (e) { sizes.observe(canvas); }
    sizes.observe(overview);
  }
  var dprQuery = null;
  function watchDpr() {
    if (!window.matchMedia) return;
    if (dprQuery) {
      if (dprQuery.removeEventListener) dprQuery.removeEventListener('change', dprChanged);
      else if (dprQuery.removeListener) dprQuery.removeListener(dprChanged);
    }
    dprQuery = window.matchMedia('(resolution: ' + (window.devicePixelRatio || 1) + 'dppx)');
    if (dprQuery.addEventListener) dprQuery.addEventListener('change', dprChanged);
    else if (dprQuery.addListener) dprQuery.addListener(dprChanged);
  }
  function dprChanged() { watchDpr(); queueDraw(); }
  watchDpr();
  // One column: the frame box's height follows the window's (sizeStage); the observer draws.
  var resizeTimer = null;
  window.addEventListener('resize', function () {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      resizeTimer = null;
      // A page where a new frame lands it stays there (a phone turned on its side).
      var landed = Math.abs(window.pageYOffset - fitScroll) <= 1;
      sizeStage();
      if (landed && Math.abs(window.pageYOffset - fitScroll) > 1) window.scrollTo(window.pageXOffset, fitScroll);
      if (!window.ResizeObserver) draw();
    }, 100);
  });

  // ---- loading and saving -------------------------------------------------------------------

  // The counts: one summary line over the grid (a live region, one line: nothing under it moves),
  // the rest in the Counts details beside it (only its body is filled, so it stays open across
  // refreshes and is not read out with each).
  var statsBody = $('rv-stats-body');
  // The line's counts are of these filters; the strip's "reviewed" is of the whole folder
  // (`frames_reviewed` of GET /v1/train/summary, which the strip's poll hands PrismShell), so
  // Counts names that one too. Null until a summary with counts arrives.
  var folderReviewed = null;
  function showFolderReviewed() {
    var at = $('rv-folder-reviewed');
    if (folderReviewed == null) { if (at) at.remove(); return; }
    var text = folderReviewed + ' (whatever the filters)';
    if (at) { at.lastChild.textContent = text; return; }
    at = el('span');
    at.id = 'rv-folder-reviewed';
    at.appendChild(el('span', 'k', 'Reviewed in the folder '));
    at.appendChild(document.createTextNode(text));
    statsBody.insertBefore(at, statsBody.firstChild);
  }
  if (window.PrismShell && window.PrismShell.onSummary) {
    window.PrismShell.onSummary(function (s) {
      folderReviewed = s && s.counted && s.frames_reviewed != null ? s.frames_reviewed : null;
      showFolderReviewed();
    });
  }
  function showCounts(j) {
    var c = j.counts || {};
    var box = $('rv-counts');
    box.textContent = '';
    statsBody.textContent = '';
    var add = function (k, v, into) {
      var s = el('span');
      s.appendChild(el('span', 'k', k + ' '));
      s.appendChild(document.createTextNode(String(v)));
      (into || statsBody).appendChild(s);
      return s;
    };
    add('Reviewed, these filters', c.reviewed || 0, box);
    add('Left, these filters', c.remaining || 0, box);
    add('Matching', j.position ? (j.position + ' of ' + j.total) : (j.total || 0), box);
    if (j.unreadable) add('Unreadable', j.unreadable, box);
    // A big folder's index still filling in: the counts and the order are of the frames so far
    // (last and short on the line, so it never pushes the others off; the whole of it in Counts).
    if (j.indexing) {
      var ix = j.indexing;
      add('Indexing', ix.total ? Math.floor(100 * (ix.done || 0) / ix.total) + '%' : '…', box).id = 'rv-indexing';
      add('Indexing', indexingRest(ix));
    }
    showFolderReviewed();
    add('Skipped', c.skipped || 0);
    add('Confirmed empty', c.empty_confirmed || 0);
    add('Rejected boxes', c.rejected_boxes || 0);
    if (c.auto_review != null) add('Auto: to review', c.auto_review);
    if (c.auto_accept != null) add('Auto: accept-ready', c.auto_accept);
    if (c.repeats_only) add('Repeat-only', c.repeats_only);
    // The boxes kept back from dismissal: how often the filter would have hidden a real object.
    // A percentage of a few boxes says nothing, so none under 20.
    var real = c.audit_accepted || 0, audited = real + (c.audit_rejected || 0);
    if (audited) {
      add('Hidden-box check:', real + ' of ' + audited + (real === 1 ? ' was' : ' were') + ' real' +
        (audited >= 20 ? ' (' + Math.round(real / audited * 100) + '%)' : ''));
    }
    var per = c.per_class || {};
    var keys = Object.keys(per);
    add('Per class', keys.length ? keys.map(function (k) { return k + ' ' + per[k]; }).join(', ') : 'none yet');
    if (j.balance) add('Reviewed frames', balanceCounts(j.balance));
    if (j.need && window.ReviewNeed) add('Reviewed boxes', ReviewNeed.counts(j.need));
    // The place of the frame the answer landed on (the HUD shows it once that frame is on screen).
    // Recommended and `balance:` re-sort the queue after every save, so a place in it jumps
    // (15, then 25, then 11): the HUD says how many frames are left instead.
    var left = reSorting();
    queuePlace = { frame: j.item ? j.item.frame : null, left: left,
      text: left ? (j.item ? String(j.total || 0) : '') : (j.position ? j.position + ' / ' + j.total : '') };
    // The counts are behind Details on a phone: the HUD's title says the order is still filling in.
    queueIndexing = !!j.indexing;
    setHudPos(true);
  }

  // The queue's place of the frame its last answer landed on ({frame, text}), and whether the
  // folder's index is still filling in.
  var queuePlace = { frame: null, text: '', left: false }, queueIndexing = false;
  // The queue's item of the frame it last landed on (GET /v1/review/next), for what only the
  // queue knows: why Recommended (`need`) or `balance=` put it there, and whether it is a random
  // pick.
  var queueItem = null;

  // A random pick (the item's `random_pick`: 1 frame in 5 of the default view, a fixed pool by
  // the path's hash): saved with `review_pick: 'random'` (the server keeps it on pool frames
  // alone), so held-out scores can be read on frames nobody chose. On the labels, so a draft
  // carries it and a saved pick shows again; a label file's own value goes back as loaded. Every
  // frame the queue served as one in this page session is remembered (`randomPicks`, also in
  // sessionStorage for a reload), so one passed with Next and saved after Back keeps its mark:
  // which picks lost it would otherwise follow the reviewer's choices.
  var RANDOM_PICKS = 'review-random-picks', RANDOM_PICKS_MAX = 2000;
  var randomPicks = R.servedPicks(PrismDraft.load(RANDOM_PICKS), null, RANDOM_PICKS_MAX);
  function noteRandomPick(item) {
    var next = R.servedPicks(randomPicks, item, RANDOM_PICKS_MAX);
    if (next.length === randomPicks.length && next[next.length - 1] === randomPicks[randomPicks.length - 1]) return;
    randomPicks = next;
    PrismDraft.save(RANDOM_PICKS, randomPicks);
  }
  function isRandomPick() {
    return !!(cur && cur.labels && cur.labels.review_pick === 'random');
  }

  // `balance=`: the reviewed frames the order weighs against, of the dimensions the Order filter
  // balances (the answer's `balance`; Recommended's reviewed boxes are ReviewNeed.counts).
  function balanceCounts(b) {
    var by = balanceBy();
    var list = function (o) { return Object.keys(o || {}).map(function (k) { return k + ' ' + o[k]; }).join(', ') || 'none'; };
    var parts = [];
    if (by.indexOf('class') >= 0) parts.push(list(b.classes) + ', empty ' + (b.empty || 0));
    if (by.indexOf('scene') >= 0) parts.push(list(b.scenes));
    if (by.indexOf('camera') >= 0) parts.push(list(b.cameras));
    return parts.join(' · ');
  }

  // Why `balance=` put this frame where it is: the reviewed frames of its rarest class, its scene
  // and its camera (the item's `balance`).
  function balanceNote(item) {
    var b = item.balance, parts = [];
    if (b.class_reviewed != null) {
      // The class part is weighed by how sure the frame is of the class (`class_score`).
      var sure = b.class_score != null && b.class_score < 1 ? ', score ' + b.class_score.toFixed(2) : '';
      parts.push(b.class != null ? b.class + ' (' + b.class_reviewed + ' reviewed' + sure + ')' : 'no wanted class (' + b.class_reviewed + ' empty frames reviewed)');
      // And by the camera's kept share of the class's proposals, when some were not kept.
      if (b.class != null && b.class_proposed != null) {
        parts.push(b.class + ' on this camera: ' + (b.class_kept || 0) + ' of ' + b.class_proposed + ' proposals kept');
      }
    }
    if (b.scene_reviewed != null) parts.push(item.scene + ' (' + b.scene_reviewed + ')');
    if (b.camera_reviewed != null) parts.push('camera ' + item.camera + ' (' + b.camera_reviewed + ')');
    return parts.length ? 'balancing: ' + parts.join(', ') : '';
  }
  // The HUD's queue slot: "15 / 250" for the frame on screen. A frame the queue did not land on
  // (Back) shows a dash. `fromCounts`: a counts answer, whose frame may still be on its way (its
  // own render shows the place then; nothing flickers meanwhile).
  // A re-sorting order shows "249 left": the queue's, whatever frame is on screen.
  function setHudPos(fromCounts) {
    if (!hudEl.pos) return;
    var q = queuePlace;
    var on = !!cur && !!q.text && (q.left || q.frame === cur.frame);
    if (fromCounts && !on && cur) return;
    hudSet(hudEl.pos, on ? q.text : '', on && q.left ? [el('span', 'rv-hud-left', 'left')] : null);
    var indexingNote = queueIndexing ? ' (the folder is still being indexed: counts and order are filling in)' : '';
    hudEl.pos.parentNode.title = on
      ? (q.left ? q.text + ' frames left. This order is worked out again after every save, so a frame has no fixed place in it.'
        : 'Frame ' + q.text.replace(' / ', ' of ') + ' of the queue') + indexingNote
      : (cur ? 'This frame is not where the queue is (an earlier frame)' : 'The place of the frame in the queue');
  }

  // Orders worked out again after every save: Recommended and `balance:` (balanceBy).
  function reSorting() { return balanceBy() !== ''; }

  var SCENE_ICONS = { day: '☀', night: '☾', ir: '◐' };
  // The HUD's frame slots: queue place, camera, scene, time, random pick (setHudBoxes does the box
  // slots, review-pace.js the pace).
  function setHud() {
    if (!hud) return;
    var r = (cur && cur.record) || {};
    setHudPos(false);
    hudSet(hudEl.camera, cur ? r.camera : '');
    if (hudEl.scene) {
      hudSet(hudEl.scene, cur && r.scene ? (r.scene === 'ir' ? 'IR' : r.scene) : '');
      if (cur && r.scene && SCENE_ICONS[r.scene]) hudEl.scene.insertBefore(el('span', 'sc', SCENE_ICONS[r.scene]), hudEl.scene.firstChild);
    }
    var P = globalThis.PrismTime;
    hudSet(hudEl.time, cur && r.timestamp ? (P ? P.day(r.timestamp) : r.timestamp) : '');
    if (hudEl.time) hudEl.time.parentNode.title = cur && r.timestamp ? 'Taken ' + (P ? P.when(r.timestamp) : r.timestamp) : 'When the frame was taken';
    var pick = $('rv-pick');
    if (pick) pick.classList.toggle('rv-off', !isRandomPick());
  }

  function fillCameras(list) {
    var sel = $('rv-camera');
    var keep = sel.value;
    var have = Array.prototype.map.call(sel.options, function (o) { return o.value; });
    (list || []).forEach(function (c) {
      if (have.indexOf(c) < 0) { var o = el('option', null, c); o.value = c; sel.appendChild(o); }
    });
    sel.value = keep;
  }

  // The class pickers' chips: the catalog's entries, the class list and the classes the queue
  // saw (model labels outside the list too).
  function buildEntries() {
    var base = catalog && catalog.entries ? catalog.entries : [];
    if (!CU) return [];
    var out = CU.mergeEntries(base, classes.concat(seenLabels));
    out.forEach(function (e) {
      if (classes.indexOf(e.name) >= 0) e.in_list = true;
      e.hidden = isHiddenClass(e.name);
    });
    return out;
  }

  // The Class filter: remember the classes the queue saw. Drawn again only when its entries
  // change: the counts refresh while a folder is indexed comes every 2 s, maybe with it open.
  var labelsDrawn = '';
  function fillLabels(list) {
    (list || []).forEach(function (c) { if (seenLabels.indexOf(c) < 0) seenLabels.push(c); });
    if (!labelPicker) return;
    var entries = buildEntries(), key = JSON.stringify(entries);
    if (key === labelsDrawn) return;
    labelsDrawn = key;
    labelPicker.setEntries(entries);
  }

  function fillClassSelect() {
    var keep = classSel.value;
    classSel.textContent = '';
    visible().forEach(function (c, i) {
      var o = el('option', null, (i + 1) + '. ' + c);
      o.value = c;
      classSel.appendChild(o);
    });
    if (visible().indexOf(keep) >= 0) classSel.value = keep;
  }

  function fillKeyHint() {
    var shown = visible().slice(0, 10).map(function (c, i) { return ((i + 1) % 10) + ' ' + c; });
    Array.prototype.forEach.call(document.querySelectorAll('.rv-key-classes, #rv-key-classes'), function (k) {
      k.textContent = shown.length ? ' (' + shown.join(', ') + ')' : '';
    });
  }

  function setMeta() {
    var m = $('rv-meta');
    if (!cur) { m.textContent = ''; setHud(); return; }
    var r = cur.record || {};
    var p = r.provenance;
    var origin = p
      ? 'imported (' + (p.url || p.dataset || p.path || r.source) + (p.time_offset_s != null ? ' at ' + p.time_offset_s + ' s' : '') + '; licence ' + (p.license || '?') + ')'
      : r.model + ' on ' + r.device;
    var parts = [cur.frame, globalThis.PrismTime ? PrismTime.when(r.timestamp) : r.timestamp, r.scene, r.camera, origin,
      p ? '' : 'threshold ' + fmtScore(r.threshold), (r.buckets || []).join(', '),
      cur.saved ? ('saved: ' + cur.labels.status) : 'not reviewed yet'];
    var ar = cur.labels && cur.labels.auto_run;
    if (ar) parts.push('auto-labelled' + (ar.labeler ? ' by ' + ar.labeler : '') + (ar.at ? ' ' + (globalThis.PrismTime ? PrismTime.when(ar.at) : ar.at) : ''));
    if (R.autoRunFoundNothing(cur.labels)) {
      parts.push('auto-label found nothing of: ' + ar.classes.join(', '));
    }
    if (cur.labels && cur.labels.bulk_accepted) parts.push('bulk accepted');
    if (cur.stale_classes) parts.push('reviewed with another class list');
    if (cur.labels && cur.labels.disagreement) parts.push('back for review: ' + cur.labels.disagreement);
    // Recommended: the frame's place in its event (one camera's activity), 1 = its first.
    if (queueItem && queueItem.frame === cur.frame && queueItem.event_rank != null) parts.push('event: frame ' + (queueItem.event_rank + 1));
    // Recommended: why it is next (the item's `need`); `balance=`: what it balances.
    if (queueItem && queueItem.frame === cur.frame && queueItem.need && window.ReviewNeed) parts.push(ReviewNeed.note(queueItem));
    else if (queueItem && queueItem.frame === cur.frame && queueItem.balance) parts.push(balanceNote(queueItem));
    m.textContent = parts.filter(Boolean).join(' · ');
    setHud();
  }

  // The workspace shows (style.css `rv-ready`) once its first frame, or "no frame", is in; at the
  // latest after READY_MS (an answer that never comes: the page's messages must be seen).
  var READY_MS = 4000;
  function ready() { root.classList.add('rv-ready'); }
  setTimeout(ready, READY_MS);

  var noneShown = false;   // "no frame matches" (or the folder is gone) in place of the frame
  function showNone(on) {
    noneShown = on;
    if (on) ready();
    $('rv-none').hidden = !on || !!missingNote.textContent;
    missingNote.hidden = !on || !missingNote.textContent;
    canvas.hidden = on;
    if (frameBox) frameBox.hidden = on;
  }

  // The folder under review is gone (an unplugged drive): that, not "no frame matches".
  var missingNote = el('p', 'form-msg error-text');
  missingNote.hidden = true;
  $('rv-none').parentNode.insertBefore(missingNote, $('rv-none'));
  function noteMissing(text) {
    missingNote.textContent = text || '';
    if (!$('rv-none').hidden || !missingNote.hidden) showNone(true);
  }

  // A big folder's index filling in (`indexing` of GET /v1/review/next, absent once done): its
  // progress in the counts, and in place of "no frame matches" while no frame has come in yet (in
  // the same paragraph, so it shows where and as that does). A counts refresh every 2 s follows it
  // until it is done, the page is hidden or left.
  var noneText = el('span'), indexNote = el('span');
  while ($('rv-none').firstChild) noneText.appendChild($('rv-none').firstChild);
  indexNote.id = 'rv-indexing-none';
  indexNote.hidden = true;
  $('rv-none').appendChild(noneText);
  $('rv-none').appendChild(indexNote);
  var indexing = null, indexTimer = null;
  var INDEX_POLL_MS = 2000;
  // The frames are still being counted at first: no "0 of 0".
  function indexingRest(ix) {
    var of = ix.total ? (ix.done || 0) + ' of ' + ix.total + ' frames' : 'the frames';
    return of + '. Counts and order are still filling in.';
  }
  function stopIndexPoll() {
    if (indexTimer) clearTimeout(indexTimer);
    indexTimer = null;
  }
  function followIndexing(ix) {
    indexing = ix || null;
    indexNote.textContent = indexing ? 'Indexing ' + indexingRest(indexing) : '';
    indexNote.hidden = !indexing;
    noneText.hidden = !!indexing;
    pollIndexing();
  }
  function pollIndexing() {
    stopIndexPoll();
    if (!indexing || document.hidden) return;
    indexTimer = setTimeout(function () {
      indexTimer = null;
      indexRefresh();
    }, INDEX_POLL_MS);
  }
  // A poll: it does not keep the session alive (`X-Prism-Poll`, live.js).
  function indexRefresh() {
    lock.whenFree(function () {
      PrismPoll.background(function () { loadNext(null, null, true, cur && cur.frame); });
    });
  }
  document.addEventListener('visibilitychange', function () {
    if (document.hidden) stopIndexPoll();
    else if (indexing && !indexTimer) indexRefresh();
  });
  // Leaving the tab (or the page kept in the back-forward cache): no refresh in the background.
  window.addEventListener('pagehide', stopIndexPoll);
  window.addEventListener('pageshow', function (e) { if (e.persisted) pollIndexing(); });

  // The queue's next frame, before it is asked for: its image (decoded by the browser) and its
  // labels (GET /v1/review/labels), so Save & next shows it at once. The labels are used for
  // PREFETCH_MAX_MS only; a save still sends the revision they came with, so labels someone changed
  // meanwhile are refused (409) rather than overwritten.
  var PREFETCH_MAX_MS = 60000;
  var prefetched = null;   // {frame, at, ctl, labels: promise of the answer or null}
  function prefetch() {
    var next = upcoming[0];
    if (!next || (cur && next === cur.frame)) return;
    if (prefetched && prefetched.frame === next && Date.now() - prefetched.at < PREFETCH_MAX_MS) return;
    prefetchImg = new Image();
    prefetchImg.src = '/v1/dataset/image?path=' + encodeURIComponent(next);
    if (prefetchImg.decode) prefetchImg.decode().catch(function () { /* loadFrame asks again */ });
    var ctl = new AbortController();
    prefetched = {
      frame: next, at: Date.now(), ctl: ctl,
      labels: api('/v1/review/labels?frame=' + encodeURIComponent(next), { signal: ctl.signal }).catch(function () { return null; })
    };
  }

  // The frame's image, decoded before it is shown (the prefetched one when it is the same URL),
  // so a frame change swaps the old frame for the new one in one paint, never through black.
  function decodedImage(url) {
    var abs = url;
    try { abs = new URL(url, location.href).href; } catch (e) { /* as given */ }
    var im = prefetchImg && prefetchImg.src === abs ? prefetchImg : null;
    if (!im) { im = new Image(); im.src = url; }
    var ready = im.decode ? im.decode()
      : new Promise(function (res, rej) { if (im.complete) res(); else { im.onload = res; im.onerror = rej; } });
    // A frame that does not decode is shown as it comes (black until it does, if ever).
    return ready.then(function () { return im; }, function () { return im; });
  }

  // Frames on their way to the screen (`loadFrame`): a counts refresh does not land over one.
  var framesLoading = 0;
  var coming = null;     // the newest one, while it is on its way: {frame, nav, ctl}
  // Back and {next-frame} after it take their frame off its stack at the press, so a quick second
  // press takes the one after. `stacks`: both as they were before, until a frame lands.
  var stacks = null;
  function take(nav) {
    if (coming && coming.nav !== nav) putBack();
    if (!stacks) stacks = { back: backStack.slice(), fwd: fwdStack.slice() };
    return (nav === 'back' ? backStack : fwdStack).pop();
  }
  // The frame on its way does not come (its load failed, or something else goes first): it is where
  // it was, for the next press or save.
  function putBack() {
    if (stacks) { backStack = stacks.back; fwdStack = stacks.fwd; stacks = null; }
    if (!coming) return;
    if (!coming.nav && cur && coming.frame !== cur.frame && upcoming[0] !== coming.frame) upcoming.unshift(coming.frame);
    coming = null;
  }

  // `p`, or a rejection once `signal` aborts (an image that never decodes cannot be aborted).
  function orAbort(p, signal) {
    return new Promise(function (resolve, reject) {
      var stop = function () { reject(new DOMException('Called off', 'AbortError')); };
      if (signal.aborted) stop(); else signal.addEventListener('abort', stop);
      p.then(resolve, reject);
    });
  }

  // The frame change on its way (Next, Back, a filter, a save's next frame) does not come: a save
  // starts on the frame on screen, or gave up on the next one. A counts refresh goes on; one that
  // waited for the Next starts now (a save's own Next goes past it: R.nextPlan).
  function callOffNext() {
    if (coming) {
      coming.ctl.abort();
      prefetchImg = null;   // it may be the image that hangs
      frameSeq++;
      putBack();
    }
    if (nextRun && !nextRun.countsOnly) {
      var counts = nextWaiting && nextWaiting.countsOnly;
      nextRun.stale = true;
      nextRun.ctl.abort();
      nextRun = nextWaiting = null;
      if (indexing) pollIndexing();
      if (counts) refreshCounts();
    }
  }

  // `nav`: 'back' ({prev-frame}) or 'forward' ({next-frame} after Back); else a move on, which
  // forgets the frames Back left.
  // The frame stays on screen until the new one's labels and decoded image are both in, then
  // everything changes in one go (a newer loadFrame wins over one still on its way). Resolves true
  // once it is on screen, else false (a newer one, or called off).
  var frameSeq = 0;
  function loadFrame(frame, nav) {
    clearReason(true);
    if (coming && coming.nav !== nav) putBack();
    framesLoading++;
    var seq = ++frameSeq;
    var url = '/v1/review/labels?frame=' + encodeURIComponent(frame);
    var pre = prefetched && prefetched.frame === frame && Date.now() - prefetched.at < PREFETCH_MAX_MS ? prefetched : null;
    if (pre) prefetched = null;
    var ctl = pre ? pre.ctl : new AbortController();
    coming = { frame: frame, nav: nav, ctl: ctl };
    var ask = function () { return api(url, { signal: ctl.signal }); };
    var labels = pre ? pre.labels.then(function (j) { return j || ask(); }) : ask();
    return orAbort(labels.then(function (j) {
      return decodedImage(j.image_url).then(function (im) { return [j, im]; });
    }), ctl.signal).then(function (got) {
      if (seq !== frameSeq) return false;
      coming = null;
      // A reopen (Rescan) never replaces edits begun while it fetched.
      if (nav === 'reopen' && dirty) return false;
      stacks = null;
      var j = got[0];
      if (cur && cur.frame !== j.frame) {
        if (nav === 'back') fwdStack.push(cur.frame);
        else { backStack.push(cur.frame); if (nav !== 'forward') fwdStack = []; }
        if (backStack.length > 200) backStack.shift();
      }
      cur = j;
      if (msgHere) say(''); else closeMsg();
      if (j.labels && R.servedAsPick(randomPicks, j.frame)) j.labels.review_pick = 'random';
      // Suggestions keep to the boxes the server named (`overlap_live_boxes`).
      R.markServed(j.labels);
      servedBoxes = JSON.parse(JSON.stringify((j.labels && j.labels.boxes) || []));
      loadHistory(camOf(j.frame));
      loadSpots(camOf(j.frame));
      if (Array.isArray(j.classes)) classes = j.classes;
      if (Array.isArray(j.hidden)) hiddenClasses = j.hidden;
      parkable = Array.isArray(j.parkable) ? j.parkable : null;
      sizeFloor = j.size_floor || null;
      undo = []; dirty = false; guard = null; lastNudge = null; gesture = null; taps = null;
      emptyBackup = null; missingAsked = null; quarter = -1; frameStart = Date.now();
      overlapsIgnored = [];
      // Asking for these frames means asking to see those boxes.
      dismissedOn = !!filtersForm.elements.auto && filtersForm.elements.auto.value === 'dismissed';
      FW = j.width || 640;
      FH = j.height || 360;
      // The CSS size keeps this ratio inside the frame box (style.css); draw sizes the buffer.
      canvas.style.setProperty('--rv-ar', String(FW / FH));
      overview.style.setProperty('--rv-ar', String(FW / FH));
      sizeStage();
      view.z = 1; view.ox = 0; view.oy = 0;
      hoverIdx = -1; hoverEdge = null;
      endOvDrag();
      selected = nextUndecided(-1);
      // A suggestion opens on the box it would drop.
      dups = dupGroups();
      suggestions = liveSuggestions();
      if (suggestions.length) selected = suggestionBox(suggestions[0]);
      // Else a dataset check suggestion opens on its box (none for an added box: the proposal).
      refinePutOff = [];
      refineDoneOn = null;
      refineCur = currentRefine();
      if (refineCur) selected = R.refineFocus(refineCur.l, boxes()).mark;
      var draftNote = restoreDraft(j);
      // The viewer's choice again, and the new frame opens on its first box (or the suggestion's
      // place) as another box would (followTarget): zoomed to it while following, or after a
      // custom view on the last frame (wheel, pinch, pan), which makes following the choice.
      view.follow = followPref();
      followTarget(viewTarget(), false, true);
      img = got[1];
      if (!img.complete) img.onload = draw;
      showNone(false);
      setMeta();
      refresh();
      revealFrame();
      ready();
      guardDock();
      prefetch();
      if (draftNote) say(draftNote[0], draftNote[1]);
      return true;
    }).then(function (landed) { framesLoading--; return landed; }, function (e) {
      framesLoading--;
      if (seq !== frameSeq) return false;   // called off, or a newer one is on its way
      putBack();
      // Gone from the dataset: never asked for again.
      if (e.status === 404) {
        [backStack, fwdStack, upcoming].forEach(function (s) { while (s.indexOf(frame) >= 0) s.splice(s.indexOf(frame), 1); });
      }
      throw e;
    });
  }

  // ---- drafts: unsaved edits across a discarded tab -------------------------------------------
  // A phone discards a background tab and reloads it later; `beforeunload` does not run there. So
  // when the page goes out of view (`pagehide`, hidden) the frame's unsaved edits are kept in
  // sessionStorage (PrismDraft, live.js) with the frame's revision. The next load opens that frame
  // and restores them only at the same revision (else nobody's edits would be overwritten
  // unseen: they are dropped and the page says so). The labels come back as the undo stack holds
  // them (the `_` page fields such as `_n` and `_checked` too), so they save exactly as if edited
  // live; one undo step returns to the frame as served. A save or another frame drops the draft.
  // One kept while its save has no answer holds what that save sent (`sent`).
  // The decisions are review-draft.js's (`Drafts`).
  var Drafts = window.ReviewDraft;
  var DRAFT = 'review';
  var draftWaiting = false;   // the draft's frame is loading: nothing is written or dropped meanwhile
  function keepDraft() {
    var keep = Drafts.keepChoice(draftWaiting, cur, dirty);
    if (keep === 'save') PrismDraft.save(DRAFT, Drafts.draftOf(cur, selected));
    else if (keep === 'drop') PrismDraft.drop(DRAFT);
  }
  // In loadFrame, once `cur` is the served frame: [message, isError] when a draft was restored or
  // dropped, else null.
  function restoreDraft(j) {
    // Only the page's first frame takes a draft back; any later load is a frame change (a
    // reload of this frame included: its edits were let go).
    if (!draftWaiting) { PrismDraft.drop(DRAFT); return null; }
    var d = PrismDraft.load(DRAFT), choice = Drafts.restoreChoice(d, j.frame, j.revision);
    if (choice === 'none') return null;
    PrismDraft.drop(DRAFT);
    if (choice === 'other') return null;
    if (choice === 'sent') {
      return ['Your save was not confirmed. This frame was saved since you opened it, most likely by that save: check its boxes.', false];
    }
    if (choice === 'edited') {
      return ['This frame was saved since you opened it, most likely by your save that was not confirmed. The edits you made after that save were dropped: check its boxes.', true];
    }
    if (choice === 'stale') {
      return ['Your unsaved edits on this frame were dropped: someone saved it since.', true];
    }
    snapshot();   // one undo step back to the frame as served; marks the frame unsaved
    cur.labels = d.labels;
    selected = Drafts.selectedOf(d, boxes().length);
    dups = dupGroups();
    suggestions = liveSuggestions();
    refineCur = currentRefine();
    if (d.sent) {
      cur.sent = d.sent;
      return ['Restored your edits. Your last save was not confirmed and had not arrived when the page opened: save again.', false];
    }
    return ['Restored your unsaved edits from before the page was closed.', false];
  }
  window.addEventListener('pagehide', keepDraft);
  document.addEventListener('visibilitychange', function () { if (document.hidden) keepDraft(); });

  // The walk of /v1/review/next running ({countsOnly, stale: answer ignored, noLanding: counts
  // only, done: promise, ctl: AbortController}), and the newest intent waiting for it (R.nextPlan
  // decides).
  var nextRun = null, nextWaiting = null;

  // A real Next is on its way: another press would only repeat the same walk.
  function nextComing() {
    return !!((nextRun && !nextRun.countsOnly) || (nextWaiting && !nextWaiting.countsOnly));
  }

  // The next frame after `after` (the first without), `note` said first; `countsOnly` refreshes
  // the counts and lists and keeps the frame on screen (and its edits). `then`: where to land when
  // `after` is no longer listed (a save took it out of the view): on `then` while it is listed, so a
  // save goes on to the frame that was next (and its place, 15 of 250 -> 15 of 249) instead of the
  // queue's start; a counts refresh passes the frame on screen, so the place shown is its own. At
  // most one walk at a time for a real Next; the promise ends once what this call asked for, or what
  // replaced it, is done.
  function loadNext(after, note, countsOnly, then) {
    var want = { after: after, note: note, countsOnly: !!countsOnly, then: then || null };
    var kind = function (w) { return w ? (w.countsOnly ? 'counts' : 'real') : null; };
    var plan = R.nextPlan(kind(nextRun), kind(nextWaiting), kind(want));
    if (plan === 'drop') return nextRun.done;
    if (plan === 'queue') {
      if (!want.countsOnly) nextRun.noLanding = true;
      nextWaiting = want;
      return nextRun.done;
    }
    if (plan === 'jump') { nextRun.stale = true; nextWaiting = null; }
    return runNext(want);
  }

  // The counts and the filters over the grid change height (a class's count wraps to a new line):
  // while the page shows the grid (landed on it, revealFrame), it is kept where it was on the screen.
  function keepGrid(fn) {
    var before = grid && !oneColumn.matches ? grid.getBoundingClientRect().top : null;
    fn();
    if (before == null || before > 8.5) return;
    var d = grid.getBoundingClientRect().top - before;
    if (Math.abs(d) > 0.5) window.scrollBy(0, d);
  }

  function runNext(want) {
    var run = { countsOnly: want.countsOnly, stale: false, noLanding: false, done: null, ctl: new AbortController() };
    var after = want.after, note = want.note, countsOnly = want.countsOnly;
    nextRun = run;
    var p = filterParams();
    if (after) p.set('after', after);
    if (want.then) p.set('then', want.then);
    // A counts refresh keeps the time limit of a poll (live.js gives one to a request without a signal).
    run.done = api('/v1/review/next?' + p.toString(), countsOnly ? {} : { signal: run.ctl.signal }).then(function (j) {
      if (run.stale) return;
      keepGrid(function () {
        showCounts(j);
        fillCameras(j.cameras);
        fillLabels(j.labels);
        limitDates(j.dates);
        noteMissing(j.folder_missing ? j.message : '');
        followIndexing(j.indexing);
      });
      var shown = !!cur || framesLoading > 0;
      if (R.nextLanding(countsOnly ? 'counts' : 'real', run.noLanding, shown) === 'counts') return;
      upcoming = Array.isArray(j.upcoming) ? j.upcoming : [];
      var text = note || '';
      if (j.wrapped) text = (text ? text + ' ' : '') + 'Back to the first frame of the queue.';
      // A save's note (green: it went through); Next's '' clears the line.
      if (text || note === '') say(text, false, !!note);
      if (!j.item) {
        if (cur) backStack.push(cur.frame);
        if (msgHere) say('');
        cur = null; img = null; undo = []; dirty = false; selected = -1;
        showNone(true); setMeta(); refresh();
        return;
      }
      queueItem = j.item;
      noteRandomPick(j.item);
      return loadFrame(j.item.frame);
    }).catch(function (e) {
      if (run.stale) return;
      ready();
      if (note) sayHere(note + ' The next frame did not load: ' + e.message);
      // Counts that did not come are no reason to take a save's error off the line.
      else if (!countsOnly || !msgHere) say(e.message, true);
      // A failed refresh does not end the indexing message: the next one may answer.
      if (indexing) pollIndexing();
    }).then(function () {
      if (nextRun !== run) return;
      var w = nextWaiting;
      nextRun = null;
      nextWaiting = null;
      if (w) return runNext(w);
    });
    return run.done;
  }

  // The counts and the lists again; the frame on screen stays.
  function refreshCounts() { return loadNext(null, null, true, cur && cur.frame); }

  // Page work that is no event, `fn`: now, or once the save on its way is over (review-lock.js). A
  // save that did not land keeps its frame and its message: then only the counts follow, and `note`
  // says what becomes of the rest.
  function whenFree(fn, note) {
    return lock.whenFree(function (landed) {
      if (landed) return fn();
      if (note) sayToo(note);
      return refreshCounts();
    });
  }

  // After a job or a bulk accept: a frame with unsaved edits stays, else the queue reloads.
  function reloadQueue() { return cur && dirty ? refreshCounts() : loadNext(); }

  // The frame on screen in words, for a message about it.
  function frameName() {
    var at = (cur.record || {}).timestamp;
    return camOf(cur.frame) + (at ? ', ' + (globalThis.PrismTime ? PrismTime.when(at) : at) : '');
  }

  // Whether answer `e` says that nothing was stored: a 4xx, or a refusal in the body. A 5xx may come
  // after the write, a 2xx that could not be read is no refusal.
  function notStored(e) { return e.status >= 400 ? e.status < 500 : !!e.body; }

  // A save as `status` that failed (`e`): its frame and its edits are still on screen.
  function saveRefused(e, status) {
    if (e.status == null) { saveUnsure('No answer from the server (' + e.message + ')', status); return; }
    if (e.status < 400 && !e.body) { saveUnsure('The server\'s answer could not be read', status); return; }
    if (!e.conflict) { sayHere(e.message); return; }
    var frame = cur.frame;
    var reload = button('Reload frame', function () {
      loadFrame(frame).then(function (landed) { if (landed) say('Reloaded the frame; your edits were dropped.'); })
        .catch(function (e2) { say(e2.message, true); });
    });
    reload.title = 'Reload ' + frame;
    sayHere('Not saved: ' + frameName() + '. ' + (cur.sent
      ? 'It was saved since you opened it, maybe by your own earlier save that was not confirmed. Reload it to see what is stored' +
        (dirty ? '; your changes on screen are not saved.' : '.')
      : e.message), reload);
  }

  // No answer to a save: it may have landed (`cur.sent` stays and words the next refusal).
  function saveUnsure(why, status) {
    var skip = status === 'skipped';
    sayHere(why + ': the ' + (skip ? 'frame may or may not be saved as skipped' : 'save may or may not have arrived') + '. ' +
      (dirty ? 'Your changes are still here. ' : '') + 'Press ' + (skip ? 'Skip' : 'Save & next') + ' again.');
  }

  function save(status) {
    if (!cur) return;
    // A drag stops where it began. Before the checks: a box it had accepted is as it was again.
    if (gesture) { abortGesture(); refresh(); hoverCursor(lastPointer); }
    if (status === 'reviewed') {
      // No second press gets past this: pressing {save} must never turn a flagged box into a label.
      var stacked = pendingDupDrops(dupGroups());
      var must = boxes().filter(function (b, i) { return stacked.indexOf(i) < 0 && mustDecide(b); }).length;
      if (must > 0) {
        say(must + ' box(es) the auto-labeler flagged (marked ?) need a decision: {accept} accepts, {reject} rejects, {reject-rest} rejects the rest.', true);
        select(selected >= 0 && mustDecide(boxes()[selected]) ? selected : firstReview(), true);
        return;
      }
      var n = reviewCount();
      if (n > 0 && !(guard && guard.frame === cur.frame && guard.count === n)) {
        guard = { frame: cur.frame, count: n };
        say(n + ' flagged hint box(es) (marked ?) are rejected on save unless you accept them; save again to reject them.', true);
        select(selected >= 0 && isReview(boxes()[selected]) ? selected : firstReview(), true);
        return;
      }
      // Then the check pass: accepted / rejected boxes not looked at (once per count).
      var u = uncheckedCount();
      if (n === 0 && u > 0 && !(guard && guard.frame === cur.frame && guard.unchecked === u)) {
        guard = { frame: cur.frame, count: 0, unchecked: u };
        say(u + ' accepted / rejected box(es) not double-checked yet (marked "to check"): {accept} keeps, {reject} rejects, or save again to save as they are.', true);
        var bs = boxes();
        if (!(selected >= 0 && isUnchecked(bs[selected]))) select(nextUndecided(-1), true);
        return;
      }
      // Then once per frame: missed objects are the commonest label error. The whole frame,
      // every box at full strength (no selection, no zoom; zooming to a box keeps following on the
      // next).
      // Always on a random pick, whatever the preference: those frames score models, so a
      // missed object there is a false miss. A frame confirmed empty was looked over already.
      if (willAskMissing()) {
        missingAsked = cur.frame;
        selected = -1;
        view.z = 1; view.ox = 0; view.oy = 0;
        refresh();
        sayNote(missingText());
        return;
      }
    }
    callOffNext();
    var body = JSON.parse(JSON.stringify(cur.labels));   // keeps auto_run, bulk_accepted, ...
    // Served as a random pick in this session: marked whatever the undo stack or a draft holds.
    if (R.servedAsPick(randomPicks, cur.frame)) body.review_pick = 'random';
    // A pending box stacked on a better one must not be accepted by the save (on the copy: a
    // refused save loses nothing).
    var dropped = status === 'reviewed' ? pendingDupDrops(dupGroups()) : [];
    dropped.forEach(function (k) { markDuplicate(body.boxes[k]); });
    // Proposals of a "don't want" class are not shown: rejected rather than resolved by default.
    (body.overlap_suggestions || []).forEach(function (s) { delete s._done; });
    // The dataset check's suggestions go back as the page holds them (answers included).
    R.refineForSave(body);
    body.boxes.forEach(function (b) {
      if (b.state === 'pending' && b.source !== 'human' && isHiddenClass(b.label)) {
        b.state = 'rejected';
        b.reason = 'other_class';
      }
    });
    // The session's box count, while the boxes still carry their served index (`_n`).
    var decisions = R.boxDecisions(servedBoxes, body.boxes);
    body.boxes.forEach(function (b) {
      delete b._checked;
      delete b._relabelled;
      delete b._adjusting;
      delete b._n;
    });
    body.version = body.version || 1;
    body.status = status;
    body.empty_confirmed = !!cur.labels.empty_confirmed;
    body.classes_version = cur.labels.classes_version || '';
    // Stacks or overlaps still there after the save: the reviewer looked and kept them, so
    // auto=overlaps and the bulk reject leave the frame alone (as saved: hints go to rejected).
    // Whatever made a pair on this visit, an accepted dataset check suggestion too
    // (R.overlapsCheckedOnSave says why the save is the look).
    if (status === 'reviewed') {
      if (R.overlapsCheckedOnSave(body.boxes, classes, hiddenClasses)) body.overlaps_checked = true;
      else delete body.overlaps_checked;
    }
    var note = dropped.length ? ' Rejected ' + dropped.length + ' pending stacked duplicate(s).' : '';
    var frame = cur.frame, w = cur.width, h = cur.height;
    var url = '/v1/review/labels?frame=' + encodeURIComponent(frame);
    if (cur.revision != null) url += '&revision=' + encodeURIComponent(cur.revision);
    if (prefetched && prefetched.frame === frame) prefetched = null;
    var on = cur, said = null;   // `said`: the save landed, and what says so
    // What was sent, until an answer says what became of it. The first save without one counts: it
    // may still land, and a later one is then refused.
    var before = on.sent;
    on.sent = before || Drafts.textOf(on.labels);
    say('');
    var limit = Math.round(window.ReviewLock.MAX_MS / 1000) + ' s';
    var me = lock.start('Saving…', function () {
      callOffNext();
      if (said) sayHere(said + ' The next frame did not come in time: Next tries again.');
      else saveUnsure('No answer from the server in ' + limit, status);
      if (document.hidden) keepDraft();
    });
    filterSettled();
    api(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: me.signal
    }).then(function (j) {
      if (!me.live) return;
      said = (j.message || 'Saved.') + note;
      me.landed = true;
      // The frame may stay on screen (the next one fails): it is saved, at this revision.
      on.revision = j.revision;
      on.saved = true;
      on.labels.status = status;
      on.sent = null;
      dirty = false;
      PrismDraft.drop(DRAFT);
      setMeta();
      lock.say(me, 'Saved. Loading the next frame…');
      if (status === 'reviewed') {
        // Once a visit: saved again (the next frame did not load), its boxes were counted before.
        if (!on.counted) pace.noteSaved(decisions, frameStart);
        on.counted = true;
        noteHistory(frame, body, w, h);
      }
      // After Back: on to the frame Back left (the counts refresh with its place), else the queue's
      // next.
      if (fwdStack.length) {
        var to = take('forward');
        say(said, false, true);
        loadNext(null, null, true, to);
        return loadFrame(to, 'forward');
      }
      return loadNext(frame, said, false, nextUp());
    }).catch(function (e) {
      if (!me.live) return;
      if (said) sayHere(said + ' The next frame did not load: ' + e.message);
      else {
        // The folder was gone before the write: no save that may have landed.
        if (notStored(e) || (e.body && e.body.folder_missing)) on.sent = before;
        saveRefused(e, status);
      }
      // A draft kept meanwhile says a save is on its way.
      if (document.hidden) keepDraft();
    }).then(function () { lock.end(me); });
  }

  // The frame the queue listed after the one on screen: a walk goes on there when a save took this
  // one out of the view (loadNext's `then`), also one that may have landed (`cur.sent`).
  function nextUp() { return upcoming[0] !== cur.frame ? upcoming[0] : null; }

  // {next-frame}: the next frame without saving; after Back, the frame Back left.
  function skipToNext() {
    if (nextComing()) return;
    if (!cur) return loadNext();
    if (!leaveOk()) return;
    if (fwdStack.length) {
      loadFrame(take('forward'), 'forward').then(function (landed) { if (landed) say(''); }).catch(function (e) { say(e.message, true); });
      return;
    }
    // Pressed again while the last frame Back left is still loading: on from that one.
    if (coming && coming.nav === 'forward') return loadNext(coming.frame, '', false, nextUp());
    loadNext(cur.frame, '', false, cur.saved || cur.sent ? nextUp() : null);
  }

  // {prev-frame}: the previous frame of this session, as saved (or not yet).
  function goBack() {
    if (!backStack.length) { say('No earlier frame in this session.'); return; }
    if (!leaveOk()) return;
    loadFrame(take('back'), 'back').then(function (landed) {
      if (landed) say('Back to an earlier frame (' + (cur.saved ? 'saved as ' + cur.labels.status : 'not saved yet') + '): {next-frame} returns, {save} saves it and returns.');
    }).catch(function (e) { say(e.message, true); });
  }

  // ---- session pace -------------------------------------------------------------------------
  // The session line, the HUD's pace slot and Details' copy (review-pace.js).
  var pace = window.ReviewPace.init({
    el: el, button: button, sessionLine: sessionLine, detailsPace: detailsPace, hudSet: hudSet, hudPace: hudEl.pace
  });

  $('rv-save').addEventListener('click', function () { save('reviewed'); });
  $('rv-skip').addEventListener('click', function () { save('skipped'); });
  $('rv-next').addEventListener('click', skipToNext);
  if (backBtn) backBtn.addEventListener('click', goBack);
  $('rv-undo').addEventListener('click', doUndo);
  $('rv-accept-all').addEventListener('click', acceptProposals);
  if (likelyBar) likelyBar.addEventListener('click', acceptLikely);
  var infoBtn = $('rv-info-toggle');
  if (infoBtn) {
    infoBtn.addEventListener('click', function () { showDetails(!root.classList.contains('rv-info-open')); });
    // Two columns: Details lies over the frame, so a click anywhere else closes it (one column
    // keeps it open with the counts and filters it shows above the frame).
    document.addEventListener('pointerdown', function (ev) {
      if (!root.classList.contains('rv-info-open') || oneColumn.matches) return;
      var box = $('rv-details');
      if ((box && box.contains(ev.target)) || infoBtn.contains(ev.target)) return;
      showDetails(false);
    });
  }
  // Details: the frame's full facts (and on one column the counts and the filters) open or closed.
  function showDetails(open) {
    root.classList.toggle('rv-info-open', open);
    if (!infoBtn) return;
    infoBtn.textContent = open ? 'Hide' : 'Details';
    infoBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  $('rv-reject-rest').addEventListener('click', rejectRest);
  if (imgBtn) imgBtn.addEventListener('click', function () { cycleImg(); canvas.focus({ preventScroll: true }); });
  if (missingBox) {
    missingBox.checked = askMissing;
    missingBox.addEventListener('change', function () { askMissing = missingBox.checked; setPref('askMissing', askMissing); });
  }
  emptyBox.addEventListener('change', function () { confirmEmpty(emptyBox.checked); });
  // The filters: the query, the page's URL, the summary line and the Date presets (review-filters.js).
  var filters = window.ReviewFilters.init({
    $: $, el: el, filtersForm: filtersForm, leaveOk: leaveOk, loadNext: loadNext, current: current, say: say,
    sayToo: sayToo, whenFree: whenFree
  });
  var filterParams = filters.filterParams, balanceBy = filters.balanceBy, filtersShown = filters.filtersShown;
  var filtersFromUrl = filters.filtersFromUrl, limitDates = filters.limitDates, filterReload = filters.filterReload;
  var filterChanged = filters.filterChanged, filterSettled = filters.filterSettled, showOverlaps = filters.showOverlaps;
  // Closing or reloading the tab with unsaved edits asks (the browser's own prompt).
  window.addEventListener('beforeunload', function (ev) {
    if (cur && dirty) { ev.preventDefault(); ev.returnValue = ''; }
  });

  // ---- keys: one table (review-keys.js) for the resolver, the tables and the hints -----------
  // review-keys.js draws the table under Panel options and the `?` overlay, wires the overlay and
  // the "Keys changed" notice, and resolves a key to an action id (K.resolve); this file maps the
  // ids to what they do. `typing`: a field that takes the key itself.
  // "Keys changed": set silently for a new reviewer, nothing changed for them.
  if (!reviewedBefore) setPref(NOTICE_PREF, true);
  var keyTable = K.init({
    el: el, button: button, dialog: keysDialog, canvas: canvas, keysBtn: keysBtn,
    noticeDialog: $('rv-keys-notice'),
    seen: function () { return pref(NOTICE_PREF, false); },
    remember: function () { setPref(NOTICE_PREF, true); },
    // A mouse or trackpad (any pointer, not just the primary one: a touch laptop has both). A
    // phone or a tablet without one sees the notice only when a key is pressed (a keyboard).
    pointer: function () { return media('(any-hover: hover), (any-pointer: fine)').matches; }
  });
  var typing = K.typing;
  // "Keys changed": once, before the first key acts (an open dialog keeps every key its own).
  if (keyTable.notice.due(false)) keyTable.notice.show();

  // What each action does. `ev`: the keydown (the digits, the arrows' direction and Shift).
  var KEY_ACTIONS = {
    accept: acceptSelected,
    reject: rejectSelected,
    park: parkSelected,
    'class': function (ev) { var d = Number(ev.code.slice(-1)); pickClass(d === 0 ? 9 : d - 1); },
    duplicate: rejectDupSelected,
    'keep-best': rejectDuplicates,
    // The overlap suggestion on screen, else the dataset check's (R.suggestionKey); no to an
    // overlap ignores it on this visit.
    'suggest-yes': function () { suggestionAnswer('suggest-yes'); },
    'suggest-no': function () { suggestionAnswer('suggest-no'); },
    unsure: toggleUnsure,
    reason: function (ev) { setReason(Number(ev.code.slice(5)) - 1); },
    'accept-likely': acceptLikely,
    'accept-proposals': acceptProposals,
    'reject-rest': rejectRest,
    empty: function () { confirmEmpty(!(cur && cur.labels.empty_confirmed)); },
    'delete': function () {
      if (selected < 0) return;
      if (boxes()[selected].source === 'human') removeBox(selected);
      else rejectWith(selected, null);
    },
    undo: doUndo,
    save: function () { save('reviewed'); },
    nudge: function (ev) {
      var step = ev.shiftKey ? 10 : 1, k = ev.key;
      nudge(k === 'ArrowLeft' ? -step : (k === 'ArrowRight' ? step : 0),
        k === 'ArrowUp' ? -step : (k === 'ArrowDown' ? step : 0));
    },
    'next-box': function () { select(stepShown(1), true); },
    'prev-box': function () { select(stepShown(-1), true); },
    escape: function () {
      // The quarter look goes back to the whole frame first; then a two-tap box waiting for its
      // corners is cancelled (Draw itself stays on), else no box is selected. The class sheet
      // (one column) closes before anything else.
      if (classSheet && !classSheet.hidden) { classGrid = false; renderDecision(); }
      else if (root.classList.contains('rv-info-open') && !oneColumn.matches) showDetails(false);
      else if (!endQuarters()) {
        if (taps) cancelTaps(true); else select(-1);
      }
    },
    'next-frame': skipToNext,
    'prev-frame': goBack,
    'zoom-fit': zoomOrFit,
    quarter: lookQuarter,
    pan: function () { spaceDown = true; if (!gesture) setCursor('grab'); },
    image: cycleImg,
    darker: function () { stepBrightness(-1); },
    brighter: function () { stepBrightness(1); },
    flatter: function () { stepContrast(-1); },
    steeper: function () { stepContrast(1); },
    'image-reset': function () { setImgView('auto', 0, 0); },
    spotlight: toggleSpotlight,
    overview: toggleOvLayout,
    hide: function () { if (!hideBoxes) { hideBoxes = true; draw(); } },
    labels: toggleTags,
    hidden: toggleDismissed,
    keys: function () { keyTable.open(); }
  };

  function suggestionAnswer(action) {
    var route = suggestionRoute(action);
    if (route === 'done') finishAdjust();
    else if (route === 'accept' || route === 'dismiss') answerRefine(route === 'accept');
    else if (route === 'overlap') acceptOverlap();
    else if (route === 'ignore') ignoreOverlap();
  }

  document.addEventListener('keydown', function (ev) {
    var t = ev.target;
    var act = K.resolve(ev, {
      dialog: function () { return !!document.querySelector('dialog[open]'); },
      reason: function () { return reasonTarget() >= 0; },
      quarter: quarterOpen,
      selected: function () { return selected >= 0; },
      route: suggestionRoute
    });
    // A letter on a box's class select is a shortcut, never "jump to the class starting with it";
    // the frame takes the focus back.
    if (t && t.tagName === 'SELECT' && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !typing(t, ev.key) &&
        !document.querySelector('dialog[open]')) {
      if (ev.key.length === 1) ev.preventDefault();
      canvas.focus({ preventScroll: true });
    }
    if (act === null) return;
    // Space scrolls the page unless the pointer or the focus is on the frame; it still marks
    // Space held, so moving onto the frame pans.
    if (act === 'pan' && !overCanvas && document.activeElement !== canvas) {
      KEY_ACTIONS.pan(ev);
      return;
    }
    ev.preventDefault();
    if (act === 'held') return;
    // A keyboard on a touch device: the notice first, and this key does nothing.
    if (keyTable.notice.due(true)) { keyTable.notice.show(); return; }
    // As if the button were let go first: most keys decide a box or bring another one into view. A
    // save takes the drag back (abortGesture), a held key only changes how the frame looks or drags.
    if (!/^(save|pan|hide)$/.test(act)) endDrag(true);
    KEY_ACTIONS[act](ev);
  });

  document.addEventListener('keyup', function (ev) {
    if (K.lifts(ev, 'hide') && hideBoxes) { hideBoxes = false; draw(); }
    if (K.lifts(ev, 'pan') && spaceDown) { spaceDown = false; if (!gesture) hoverCursor(lastPointer); }
  });
  window.addEventListener('blur', function () {
    var redraw = hideBoxes;
    hideBoxes = false; spaceDown = false;
    if (redraw) draw();
  });

  // ---- follow a job, bulk tools -------------------------------------
  // review-bulk.js: the job followed above the frame, the Bulk tools and the overlap check.
  window.ReviewBulk.init({
    $: $, el: el, report: report, postJson: postJson, button: button, msg: msg, filtersForm: filtersForm,
    reloadQueue: function () { return whenFree(reloadQueue); }, showOverlaps: showOverlaps, filterReload: filterReload,
    forgetHistories: forgetHistories
  });

  // ---- folder under review -------------------------------------------------------------------

  function setFolder(dir) {
    if (!leaveOk()) return;
    var box = $('rv-folder-msg');
    box.textContent = 'Switching...';
    box.className = 'form-msg';
    postJson('/v1/review/folder', { dir: dir }).then(function () {
      dirty = false;   // asked above: no second prompt on the reload
      location.reload();
    }).catch(function (e) { box.textContent = e.message; box.className = 'form-msg error-text'; });
  }

  $('rv-folder').addEventListener('submit', function (ev) {
    ev.preventDefault();
    setFolder(ev.target.elements.dir.value.trim());
  });
  if ($('rv-folder-reset')) {
    $('rv-folder-reset').addEventListener('click', function () { setFolder(''); });
  }

  // Rescan folder (review-rescan.js).
  window.ReviewRescan.init({
    $: $, postJson: postJson, loadNext: loadNext, loadFrame: loadFrame, current: current,
    edited: function () { return dirty; }, whenFree: whenFree
  });

  // ---- class pickers ------------------------------------------------------------------------

  function initPickers() {
    if (!CP) return;
    var entries = buildEntries();
    var labelHidden = $('rv-label');
    var holder = $('rv-label-picker');
    if (holder && labelHidden) {
      var reload = filterChanged;
      labelPicker = CP.create(holder, {
        entries: entries, selected: labelHidden.value ? labelHidden.value.split(',') : [], mode: 'compact', label: 'Class', emptyText: 'any',
        onChange: function (sel) { labelHidden.value = sel.join(','); reload(); }
      });
    }
    var showHolder = $('rv-show-picker');
    if (showHolder) {
      CP.create(showHolder, {
        entries: entries, selected: [], mode: 'compact', emptyText: 'all classes',
        onChange: function (sel) { shownLabels = sel; refresh(); }
      });
    }
  }

  fillKeyHint();
  if (CP) {
    CP.fetchCatalog().then(function (c) {
      catalog = c;
      if (Array.isArray(c.classes)) classes = c.classes;
      hiddenClasses = Array.isArray(c.hidden) ? c.hidden : [];
      fillClassSelect();
      fillKeyHint();
    }).catch(function () { catalog = null; }).then(function () {
      initPickers();
      refresh();
    });
  }
  // A link may name one frame (`?frame=<scene>/<camera>/<date>/<stem>.jpg`, the Refine tab's
  // "Check these"): read before filtersShown rewrites the address without it.
  var linkFrame = Drafts.linkFrame(new URLSearchParams(location.search).get('frame'));
  filtersFromUrl();
  filtersShown();
  // A draft (above) opens its frame; the queue's counts load beside it. Gone: the queue as usual.
  var first = Drafts.start(PrismDraft.load(DRAFT), linkFrame);
  if (first.from === 'draft') {
    draftWaiting = true;
    loadNext(null, null, true, first.frame);
    loadFrame(first.frame).then(function () { draftWaiting = false; }, function () {
      draftWaiting = false;
      PrismDraft.drop(DRAFT);
      say('Your unsaved edits from before the page was closed were dropped: their frame is gone.', true);
      loadNext();
    });
  } else if (first.from === 'link') {
    // The frame the link names, the counts beside it; Next goes on in the link's filters. Gone: the
    // queue as usual.
    loadNext(null, null, true, first.frame);
    loadFrame(first.frame).catch(function () {
      say('The frame in the link is not in the dataset (any more): showing the queue.', true);
      loadNext();
    });
  } else {
    loadNext();
  }
})();
