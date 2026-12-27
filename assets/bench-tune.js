// Blue Onyx Prism: Benchmark step 3, Tune & save (templates/benchmark/tune.html; after
// bench-charts.js, bench-shell.js and bench-frames.js).
// One combo: GET /v1/benchmark/tune?model=&device=&set= (the 0.01 grid, the suggested pick, its
// cross-validated figure and interval, the target, the saved value, savable or why not). The chart
// draws the goal metric, recall and precision (left axis) and FA/100 dashed (right axis), the
// suggested line with the equally good band, the saved line and the slider's cursor; the slider
// moves over the grid (input: the cursor and the numbers, no request; release: the example strips
// from GET /v1/benchmark/tune/images, debounced, the previous request aborted). Save writes the
// slider's value: POST /v1/benchmark/apply-profiles `profile=<device>|<value>|<model>` (and
// `use=<device>|<model>` when Run on names another device); a low-confidence pick asks first, in
// the page, and so does a suggestion on images its model trained on, or may have (the server's
// `trainedOn`; not a value of the slider), which Save all leaves out and names; a pick on another model's detections (relative) or on a flat curve, or a target not
// met, cannot be saved (the server's `notSavable`). Save sits in a bar under the strips that stays
// at the window's foot while they scroll (BenchCore.saveLine: what it replaces, where the model
// runs); the side card's counts line is the grid's (BenchCore.countsLine, the strips' totals); a
// model that is not enabled gets a note with a link to its Config row (BenchCore.configState).
// All models and devices: the Compare view's rows of the same set, each with its own Tune view's
// suggestion (`picks=1`: saved, suggested, the goal and FA/100 at both, why it cannot be saved), as
// the card shows it: Compare's own suggestion is picked on the classes all its models know. Save
// all / Save thresholds only post those values. Run on: the device each model is set to; a save posts
// `use=` only for a device chosen here that is another one (`newDevice`), Save all only one its table
// has a row for (else it is named as not saved), and the choice is gone once saved. Every save answers with Undo (the server's `undo` pairs) and, when a device change waits
// for one, Restart now.
(function () {
  "use strict";
  var BC = window.BenchCore, PB = window.PrismBench, S = window.BenchShell, C = PB.charts, F = window.BenchFrames, el = PB.el, fmt = BC.fmt;
  if (!S || !C || !F) return;
  var $ = function (id) { return document.getElementById(id); };
  var params = new URLSearchParams(location.search);
  var st = {model: params.get("model") || "", device: params.get("device") || "", set: params.get("set") || "", compare: null, picks: [], picksNote: "", tune: null, t: null, useDev: {}, cfg: null, strips: null, err: null};
  // One Compare and one tune request at a time, the latest choice wins (PrismPoll.latest).
  var compareLoads = PrismPoll.latest(), tuneLoads = PrismPoll.latest();
  var bodyEl = $("tune-body"), emptyEl = $("tune-empty");
  function say(box, text, kind, extra) {
    var p = el("div", {class: kind === "error" ? "bn-error" : "notice"}, [el("span", {text: text})].concat(extra || []));
    box.replaceChildren(p);
  }
  var cap = PrismFmt.cap;

  // ---- the objective --------------------------------------------------------------------------------
  // What the chart's goal line shows: the tuning objective's value at each grid row.
  function objectiveOf(t) { return BC.parseGoal(t.objective) || {kind: "f1", target: null}; }
  function valueAt(row, o) {
    if (!row) return null;
    switch (o.kind) {
      case "f1": return row.f1; case "f2": return row.f2; case "f05": return row.f05;
      case "precision": case "recall_at_fa": return row.recall;
      case "recall": return row.precision;
      case "fpr": return row.tpr;
      case "youden": return BC.has(row.tpr) && BC.has(row.fpr) ? row.tpr - row.fpr : null;
    }
    return row.f1;
  }
  function rowAt(t, x) {
    if (!t || !BC.has(x)) return null;
    var best = null;
    t.grid.forEach(function (r) { if (!best || Math.abs(r.threshold - x) < Math.abs(best.threshold - x)) best = r; });
    return best && Math.abs(best.threshold - x) < 0.006 ? best : null;
  }

  // ---- loading ------------------------------------------------------------------------------------
  function api(path, q) {
    var parts = [];
    Object.keys(q).forEach(function (k) { if (BC.has(q[k]) && q[k] !== "") parts.push(encodeURIComponent(k) + "=" + encodeURIComponent(q[k])); });
    return S.withGoal(path + (parts.length ? "?" + parts.join("&") : ""));
  }
  function remember() {
    var p = new URLSearchParams(location.search);
    ["model", "device", "set"].forEach(function (k) { if (st[k]) p.set(k, st[k]); else p.delete(k); });
    var q = p.toString();
    if (history.replaceState) history.replaceState(null, "", location.pathname + (q ? "?" + q : ""));
  }
  // The Compare rows of the chosen set (the table and Save all): true once they are in.
  function loadCompare() {
    var t = compareLoads.begin();
    bodyEl.setAttribute("aria-busy", "true"); // until the set's rows (and its tune view) show
    return PB.getJSON(api("/v1/benchmark/compare", {set: st.set, picks: 1}), t.init).then(function (j) {
      if (!t.wins(j)) return false; // a newer choice took its place
      if (!tuneLoads.busy()) bodyEl.removeAttribute("aria-busy");
      if (j._status === 404) { bodyEl.hidden = true; emptyEl.hidden = false; return false; }
      if (!j.success) { showError((j.message || "The results did not load.") + " Reload the page to try again.", "compare"); return false; }
      if (st.err === "compare") showError("");
      st.compare = j.compare; st.picks = j.picks || []; st.picksNote = j.picksNote || "";
      if (!st.set && j.compare.set) st.set = j.compare.set.id;
      S.setGoal(j.compare.goal);
      return true;
    });
  }
  // The Compare rows Save all would post: only those of the set the page shows.
  function tableSet() { return st.compare && st.compare.set ? st.compare.set.id : null; }
  // `from`: which load failed ("compare" | "tune"), so a later success of the same clears it.
  function showError(text, from) {
    var e = $("t-error"); e.textContent = text; e.hidden = !text; st.err = text ? from || "tune" : null;
    if (!text) return;
    // Skeletons give way to a line saying nothing loaded (what did load stays).
    var none = function () { return el("p", {class: "muted small", text: "Not loaded."}); };
    if (!st.tune) { $("t-chart").replaceChildren(none()); $("t-side").replaceChildren(none()); $("t-examples").replaceChildren(el("h3", {text: "What you would miss and what would alert"}), none()); }
    if (!st.compare) $("t-all").replaceChildren(el("tbody", {}, [el("tr", {}, [el("td", {text: "Not loaded."})])]));
  }
  function loadTune() {
    var t = tuneLoads.begin();
    bodyEl.setAttribute("aria-busy", "true");
    return PB.getJSON(api("/v1/benchmark/tune", {model: st.model, device: st.device, set: st.set}), t.init).then(function (j) {
      if (!t.wins(j)) return; // a newer choice took its place
      if (!compareLoads.busy()) bodyEl.removeAttribute("aria-busy");
      if (!j.success) { showError((j.message || "This combo did not load.") + " Choose another model or device.", "tune"); return; }
      showError("");
      st.tune = j.tune; st.model = j.tune.model; st.device = j.tune.device; st.set = j.tune.set;
      resultBox.replaceChildren();
      st.t = j.tune.suggested ? j.tune.suggested.threshold : (j.tune.saved ? j.tune.saved.threshold : 0.5);
      S.setGoal(j.tune.goal);
      S.setSet(st.set);
      remember(); renderSelects(); renderTune(); loadStrips();
    });
  }
  // The set's rows, then the combo's tune view when the one shown is of another set (or none),
  // or always with `fresh` (the saved results changed). Whichever call wins does both, so a
  // refresh that replaces a set change's load still loads that set's tune view.
  function loadSet(fresh) {
    return loadCompare().then(function (ok) {
      if (!ok) return;
      if (!st.model) {
        // The best row, one whose threshold can be saved first.
        var fair = st.compare.rows.filter(function (r) { return r.block === "ok"; });
        var r0 = fair.filter(function (r) { return !notSavable(r); })[0] || fair[0] || st.compare.rows[0];
        if (r0) { st.model = r0.model; st.device = r0.device; }
      }
      if (!st.model) { bodyEl.hidden = true; emptyEl.hidden = false; return; }
      renderAll();
      if (fresh || !st.tune || st.tune.set !== st.set || tuneLoads.busy()) loadTune();
    });
  }
  function start() { loadSet(false); }

  // ---- selects ------------------------------------------------------------------------------------
  function option(v, text, on) { var o = el("option", {value: v, text: text}); o.selected = !!on; return o; }
  function renderSelects() {
    var rows = (st.compare && st.compare.rows) || [], models = [];
    rows.forEach(function (r) { if (models.indexOf(r.model) < 0) models.push(r.model); });
    if (st.model && models.indexOf(st.model) < 0) models.push(st.model);
    $("t-model").replaceChildren.apply($("t-model"), models.map(function (m) { return option(m, m, m === st.model); }));
    var devs = (st.tune && st.tune.devices) || rows.filter(function (r) { return r.model === st.model; }).map(function (r) { return r.device; });
    if (st.device && !devs.some(function (d) { return BC.sameDevice(d, st.device); })) devs = devs.concat([st.device]);
    var label = function (d) { var r = rows.filter(function (x) { return x.model === st.model && BC.sameDevice(x.device, d); })[0]; return d + (r && r.deviceLabel ? " (" + r.deviceLabel + ")" : ""); };
    $("t-device").replaceChildren.apply($("t-device"), devs.map(function (d) { return option(d, label(d), BC.sameDevice(d, st.device)); }));
    var titles = {};
    ((st.compare && st.compare.sets) || []).forEach(function (s) { titles[s.id] = s.title + " · " + fmt.int(s.frames) + " frames"; });
    var sets = (st.tune && st.tune.sets) || [st.set];
    $("t-set").replaceChildren.apply($("t-set"), sets.map(function (s) { return option(s, titles[s] || s, s === st.set); }));
  }
  $("t-model").addEventListener("change", function (e) { st.model = e.target.value; st.device = ""; loadTune(); });
  $("t-device").addEventListener("change", function (e) { st.device = e.target.value; loadTune(); });
  // A set change: the tune answer in flight is of the set before (it would pull the page back).
  $("t-set").addEventListener("change", function (e) { st.set = e.target.value; $("t-all-confirm").hidden = true; tuneLoads.stop(); loadSet(false); });

  // ---- chart ----------------------------------------------------------------------------------------
  var chartSvg = null;
  function drawChart() {
    var t = st.tune, box = $("t-chart"), o = objectiveOf(t);
    var faMax = C.niceMax(Math.max(5, Math.max.apply(null, t.grid.map(function (r) { return r.fa100 || 0; }))));
    var name = t.objectiveName || "Goal";
    // The left axis runs from 0, or from under it where Youden's J is below 0 (more alerts on empty frames).
    var least = Math.min.apply(null, t.grid.map(function (r) { return valueAt(r, o) || 0; }).concat([0])), yMin = Math.floor(least * 4) / 4;
    var series = [
      {id: "goal", label: name, cls: "c-f", points: t.grid.map(function (r) { return {x: r.threshold, y: valueAt(r, o)}; })},
      {id: "recall", label: "Recall", cls: "c-r", points: t.grid.map(function (r) { return {x: r.threshold, y: r.recall}; })},
      {id: "precision", label: "Precision", cls: "c-p", points: t.grid.map(function (r) { return {x: r.threshold, y: r.precision}; })},
      {id: "fa", label: "FA/100 empty", cls: "c-fa", right: true, points: t.grid.map(function (r) { return {x: r.threshold, y: r.fa100}; })}
    ];
    var sug = t.suggested, saved = t.saved, marks = [], hl = [];
    if (sug) marks.push({x: sug.threshold, cls: "bn-mark sug", label: "suggested " + fmt.n2(sug.threshold), textCls: "t-sug"});
    if (saved && (!sug || Math.abs(saved.threshold - sug.threshold) > 0.004)) marks.push({x: saved.threshold, cls: "bn-mark saved", label: "saved " + fmt.n2(saved.threshold)});
    if (t.target) {
      if (o.kind === "recall_at_fa") hl.push({y: o.target, right: true});
      else hl.push({y: o.target});
    }
    var first = t.grid.length ? t.grid[0].threshold : 0.05, last = t.grid.length ? t.grid[t.grid.length - 1].threshold : 1;
    chartSvg = C.lineChart(series, {
      title: name + ", recall, precision and false alerts against the threshold for " + t.model + " on " + t.device,
      desc: "Left axis " + yMin + " to 1: " + name + ", recall, precision. Right axis: false alerts per 100 empty frames (dashed). The table below the slider lists every value.",
      xMin: first, xMax: last, xTicks: [0.05, 0.25, 0.5, 0.75, 1].filter(function (v) { return v >= first - 1e-9 && v <= last + 1e-9; }), xFmt: function (v) { return v.toFixed(2); },
      yMin: yMin, yTicks: [-1, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1].filter(function (v) { return v >= yMin; }), yFmt: function (v) { return v.toFixed(2); }, yHover: fmt.n2, xName: "threshold", xHover: fmt.n2,
      right: {max: faMax, label: "FA/100", fmt: function (v) { return String(Math.round(v)); }, hover: fmt.n1},
      bands: sug && sug.plateau ? [{x1: sug.plateau[0], x2: sug.plateau[1]}] : [], marks: marks, hlines: hl, top: 30,
      cursor: {x: st.t}, xLabel: "threshold →", avail: box.clientWidth,
      width: Math.min(900, Math.max(300, box.clientWidth || 560)), height: box.clientWidth < 500 ? 260 : 300,
      onPick: function (x) { setT(x, true); }
    });
    box.replaceChildren(chartSvg);
    var lg = $("t-legend");
    lg.replaceChildren.apply(lg, [["c-f", name, false], ["c-r", "Recall", false], ["c-p", "Precision", false], ["c-fa", "False alerts /100 empty (right axis)", true]].map(function (l) {
      return el("li", {class: l[0]}, [el("span", {class: "ln" + (l[2] ? " dash" : ""), "aria-hidden": "true"}), el("span", {text: l[1]})]);
    }));
    renderGridTable();
  }
  function renderGridTable() {
    var t = st.tune, o = objectiveOf(t), d = $("t-table-d");
    if (!d.open) return;
    var rows = t.grid.map(function (r) {
      return el("tr", {}, [el("td", {class: "num", "data-label": "Threshold", text: fmt.n2(r.threshold)}), el("td", {class: "num", "data-label": t.objectiveName, text: fmt.n2(valueAt(r, o))}),
        el("td", {class: "num", "data-label": "Recall", text: fmt.n2(r.recall)}), el("td", {class: "num", "data-label": "Precision", text: fmt.n2(r.precision)}),
        el("td", {class: "num", "data-label": "FA/100 empty", text: fmt.n1(r.fa100)}), el("td", {class: "num", "data-label": "TP / FP / FN", text: r.tp + " / " + r.fp + " / " + r["fn"]})]);
    });
    var tb = el("table", {class: "bn-table rcards"}, [el("thead", {}, [el("tr", {}, ["Threshold", t.objectiveName, "Recall", "Precision", "FA/100 empty", "TP / FP / FN"].map(function (h) { return el("th", {class: "num", scope: "col", text: h}); }))]), el("tbody", {}, rows)]);
    $("t-table").replaceChildren(tb);
  }
  $("t-table-d").addEventListener("toggle", function () { if (st.tune) renderGridTable(); });

  // ---- slider and numbers ---------------------------------------------------------------------------
  var slider = $("t-slider");
  function setT(x, release) {
    var r = rowAt(st.tune, x); if (!r) return;
    st.t = r.threshold;
    slider.value = String(Math.round(st.t * 100));
    if (chartSvg) chartSvg.setCursor(st.t);
    renderSide(); updateSave();
    if (release) loadStripsSoon();
  }
  slider.addEventListener("input", function () { setT(parseInt(slider.value, 10) / 100, false); });
  slider.addEventListener("change", function () { setT(parseInt(slider.value, 10) / 100, true); });
  $("t-reset").addEventListener("click", function () { if (st.tune && st.tune.suggested) setT(st.tune.suggested.threshold, true); });

  function big(k, v, d) { return el("div", {}, [el("span", {class: "k", text: k}), el("span", {class: "v", text: v}), d]); }
  function delta(a, b, better, dp) {
    if (!st.tune.saved) return el("span", {class: "d", text: "nothing saved for this device"});
    if (!BC.has(b)) return el("span", {class: "d", text: "no figure at the saved " + fmt.n2(st.tune.saved.threshold)});
    if (!BC.has(a)) return el("span", {class: "d", text: "-"});
    var d = a - b;
    if (Math.abs(d) < (dp === 1 ? 0.05 : 0.005)) return el("span", {class: "d", text: "same as saved"});
    var good = better === "up" ? d > 0 : d < 0;
    return el("span", {class: "d " + (good ? "up" : "down"), text: fmt.signed(d, dp === undefined ? 2 : dp) + " vs saved " + fmt.n2(st.tune.saved.threshold)});
  }
  function renderSide() {
    var t = st.tune, box = $("t-side"), o = objectiveOf(t), sug = t.suggested, kids = [];
    var at = rowAt(t, st.t), sv = t.saved ? rowAt(t, t.saved.threshold) : null;
    $("t-out").textContent = fmt.n2(st.t);
    slider.setAttribute("aria-valuetext", fmt.n2(st.t) + (sug && Math.abs(st.t - sug.threshold) < 0.004 ? ", suggested" : ""));
    if (sug) {
      kids.push(el("h3", {text: "Suggested " + fmt.n2(sug.threshold)}));
      // How it was validated; the server's low-confidence reason (too little data to rely on, or a
      // fold that borrowed the pick on every frame) follows as its own line.
      var cv = BC.cvText(t);
      var range = BC.rangeText(sug.plateau);
      kids.push(el("p", {class: "small muted", text: cv + " " + (range ? "Equally good: " + range + "." : "No other value scores as well.")}));
    } else kids.push(el("h3", {text: "No suggestion"}));
    if (t.classesNote) kids.push(el("p", {class: "small muted", text: t.classesNote}));
    if (t.lowConfidence) kids.push(el("p", {class: "warn small", text: cap(t.lowConfidence)}));
    if (t.trainedOn && t.savable) kids.push(el("p", {class: "warn small", text: cap(t.trainedOn) + "."}));
    if (t.flatNote) kids.push(el("p", {class: "warn small", text: t.flatNote}));
    if (t.target) kids.push(el("p", {class: (t.target.met ? "notice" : "warn") + " small", text: "Target " + t.target.text + (t.target.met ? BC.targetMetOn(t) : ". Saving is off.")}));
    if (t.relative) kids.push(el("p", {class: "warn small", text: "These images have no labels: the curve is against another model's detections, so it cannot be saved."}));
    kids.push(el("p", {class: "small", text: "At " + fmt.n2(st.t) + (sug && Math.abs(st.t - sug.threshold) < 0.004 ? " (suggested)" : "") + ":"}));
    var sv0 = function (f) { return sv ? f(sv) : null; };
    kids.push(el("div", {class: "bn-big"}, [
      big(t.objectiveName, fmt.n2(valueAt(at, o)), delta(valueAt(at, o), sv0(function (r) { return valueAt(r, o); }), "up")),
      big("Recall (found)", fmt.n2(at && at.recall), delta(at && at.recall, sv0(function (r) { return r.recall; }), "up")),
      big("Precision (right)", fmt.n2(at && at.precision), delta(at && at.precision, sv0(function (r) { return r.precision; }), "up")),
      big("False alerts /100 empty", fmt.n1(at && at.fa100), delta(at && at.fa100, sv0(function (r) { return r.fa100; }), "down", 1))
    ]));
    if (at) kids.push(el("p", {class: "small muted", id: "t-counts", text: BC.countsLine(at, t.emptyFrames)}));
    box.replaceChildren.apply(box, kids);
  }

  // ---- example strips ---------------------------------------------------------------------------------
  var stripTimer = null, stripCtl = null;
  function loadStripsSoon() { clearTimeout(stripTimer); stripTimer = setTimeout(loadStrips, 250); }
  function loadStrips() {
    var t = st.tune; if (!t) return;
    if (stripCtl) stripCtl.abort();
    var ctl = window.AbortController ? new AbortController() : null; stripCtl = ctl;
    var thr = st.t, q = {model: t.model, device: t.device, set: t.set, threshold: thr.toFixed(2), limit: 6};
    var box = $("t-examples"); box.setAttribute("aria-busy", "true");
    Promise.all(["miss", "fa"].map(function (k) { return PB.getJSON(api("/v1/benchmark/tune/images", Object.assign({kind: k}, q)), ctl ? {signal: ctl.signal} : {}); })).then(function (js) {
      if (js.some(function (j) { return j.aborted; })) return;
      stripCtl = null; box.removeAttribute("aria-busy");
      var kids = [el("h3", {text: "At " + fmt.n2(thr) + ": what you would miss and what would alert"})];
      ["miss", "fa"].forEach(function (k, i) {
        var j = js[i], name = k === "miss" ? "Misses" : "False alerts";
        if (!j.success) { kids.push(el("p", {class: "bn-error small", text: name + ": " + (j.message || "did not load") + "."})); return; }
        var ex = j.images, link = "/benchmark/images?model=" + encodeURIComponent(t.model) + "&device=" + encodeURIComponent(t.device) + "&set=" + encodeURIComponent(t.set) + "&threshold=" + thr.toFixed(2) + "&kind=" + k;
        // The counts are the side card's line (one source: the grid), so the heading has none.
        kids.push(el("p", {class: "small"}, [el("strong", {text: name}), " ", ex.total ? el("a", {class: "bn-seeall", href: S.withGoal(link), text: "see all"}) : null]));
        if (!ex.frames.length) kids.push(el("p", {class: "muted small", text: k === "miss" ? "Nothing missed at this threshold." : "No false alert at this threshold."}));
        else kids.push(el("div", {class: "bn-thumbs strip"}, ex.frames.map(function (f) { return F.thumb(f, {threshold: thr, model: t.model, device: t.device}); })));
      });
      box.replaceChildren.apply(box, kids);
    });
  }

  // ---- saving -----------------------------------------------------------------------------------------
  function configModel(name) {
    var p = st.cfg; if (!p || !p.models) return null;
    return p.models.filter(function (m) { return String(m.name).toLowerCase() === String(name).toLowerCase(); })[0] || null;
  }
  // The device the model is set to (what the config resolves to), else the one it runs on.
  function configuredDevice(model) {
    var m = configModel(model);
    return m ? m.resolvedDevice || (m.running && m.running.device) || null : null;
  }
  // The other device chosen for `model` under Run on, not saved yet: what a save's `use=` posts
  // (null: nothing chosen, or the device it is set to). Only for a model of the config.
  function newDevice(model) {
    var to = st.useDev[model], now = configuredDevice(model);
    if (!to || (st.cfg && !configModel(model))) return null;
    return now && BC.sameDevice(to, now) ? null : to;
  }
  // The device ticked under Run on: null while it is not known.
  function chosenDevice(model) { return newDevice(model) || configuredDevice(model); }
  // Where the model serves now, for the words "in use" and "runs on": the device it is loaded on
  // (after a save the old one until the new one has loaded), else the one it is set to; nothing for
  // a model the config has but does not enable (its note says so; it runs nowhere).
  function servesOn(model) {
    var m = configModel(model);
    return m && m.enabled !== false ? (m.running && m.running.device) || m.resolvedDevice || null : null;
  }
  // A device saved for a model is no choice any more: the config says it from now on. One chosen
  // since the save was sent stays a choice.
  function afterSave(pairs) {
    pairs.forEach(function (p) {
      var i = p[1].indexOf("|"), m = p[1].slice(i + 1);
      if (p[0] === "use" && st.useDev[m] === p[1].slice(0, i)) delete st.useDev[m];
    });
    window.PrismLive.poll();
    refresh();
  }
  // The single save's answer: one node, kept through the card's re-renders.
  var resultBox = el("div", {class: "bn-result", role: "status", "aria-live": "polite"});
  // `suggested`: the thresholds among `pairs` are suggestions, not values of the slider. `buttons` rest
  // until the answer, and while an Undo runs: a second save into the same `box` would take the Undo of the
  // first away. (A card drawn again meanwhile has a new Save, which does not rest.)
  function post(pairs, label, box, buttons, suggested) {
    var b = new URLSearchParams(); pairs.forEach(function (p) { b.append(p[0], p[1]); });
    buttons.forEach(function (x) { x.disabled = true; });
    box.replaceChildren(el("p", {class: "muted small", text: "Saving…"}));
    return PB.post("/v1/benchmark/apply-profiles", b).then(function (j) {
      buttons.forEach(function (x) { x.disabled = false; });
      if (!j.success) { say(box, (j.message || "Nothing was saved.") + " Nothing changed.", "error"); return j; }
      var extra = [];
      if (j.undo && j.undo.length) {
        var u = el("button", {type: "button", class: "small secondary", text: "Undo"});
        u.addEventListener("click", function () {
          var rest = buttons.concat(u); rest.forEach(function (x) { x.disabled = true; });
          PB.post("/v1/benchmark/apply-profiles", new URLSearchParams(j.undo.map(function (p) { return [p[0], p[1]]; }))).then(function (k) {
            rest.forEach(function (x) { x.disabled = false; });
            say(box, k.success ? "Undone: the previous values are back." : (k.message || "Not undone.") + " Try again.", k.success ? "ok" : "error", k.success ? [] : [u]);
            if (k.success) afterSave(j.undo);
          });
        });
        extra.push(u);
      }
      if (j.needsRestart && !j.restarting) {
        var r = el("button", {type: "button", class: "small danger", text: "Restart now"});
        r.addEventListener("click", function () { confirmRestart(box, r); });
        extra.push(r);
      }
      // A suggestion that changed something: for which goal, and that it is of another machine's results.
      var set = j.changes && j.changes.profiles, picked = suggested && set && set.length, tried = picked ? S.triedGoal() : null;
      say(box, (j.message || label) + (j.needsRestart ? " The device change waits for a restart." : "") + (tried ? " Picked for the goal you are trying (" + tried + "), which is not saved." : "") + (picked && st.picksNote ? " " + st.picksNote : ""), "ok", extra);
      afterSave(pairs);
      return j;
    });
  }
  function confirmRestart(box, r) {
    var c = el("div", {class: "bn-confirm", role: "alertdialog"}, [el("p", {text: "Restart the server now? It reloads the config file and recompiles the enabled models; Blue Iris gets no answers for a few seconds."})]);
    var yes = el("button", {type: "button", class: "danger", text: "Restart"}), no = el("button", {type: "button", class: "secondary", text: "Cancel"});
    yes.addEventListener("click", function () { c.remove(); window.PrismLive.restart(r, {confirmed: true}); });
    no.addEventListener("click", function () { c.remove(); r.focus(); });
    c.appendChild(el("div", {class: "actions"}, [yes, no]));
    box.appendChild(c); yes.focus();
  }
  // The selected model is in the config but not enabled: a saved threshold does nothing yet.
  function noteDisabled() {
    var box = $("t-off"), c = st.tune && BC.configState(st.cfg && st.cfg.models, st.tune.model);
    if (!c || c.enabled) { box.hidden = true; return; }
    box.replaceChildren(st.tune.model + " is not enabled: a saved threshold does nothing until you enable it on ",
      el("a", {href: "/config#mrow-" + encodeURIComponent(c.key), text: "Config > Models"}), ".");
    box.hidden = false;
  }
  // The card again after what it shows changed: not while its question is open (that would close it
  // unread), then once it is answered.
  var cardWaits = false;
  function redrawCard() { if ($("t-save-confirm").hidden) renderSave(); else cardWaits = true; }
  function cardAnswered() { if (cardWaits) redrawCard(); }
  // The card holds what is saved now and where the model runs; the bar under the strips (sticky
  // while they scroll) holds Save, one line on what it replaces, and its confirmation.
  function renderSave() {
    var t = st.tune, box = $("t-save"), kids = [el("h3", {text: "Saved now"})];
    kids.push(el("p", {class: "small muted", text: t.saved ? fmt.n2(t.saved.threshold) + " (" + t.saved.source + ")" : "Nothing saved for this device."}));
    var btn = el("button", {type: "button", id: "t-save-one", text: "Save " + fmt.n2(st.t) + " for " + t.model + " on " + t.device});
    btn.disabled = !t.savable;
    var conf = $("t-save-confirm");
    conf.hidden = true; conf.replaceChildren(); cardWaits = false;
    $("t-save-btns").replaceChildren(btn);
    $("t-save-bar").appendChild(resultBox);
    $("t-save-bar").hidden = false;
    noteDisabled();
    if (t.confirm && t.savable) kids.push(el("p", {class: "small muted", text: "Low confidence: saving asks you to confirm first."}));
    else if (t.trainedOn && t.savable) kids.push(el("p", {class: "small muted", text: "Saving the suggested value asks you to confirm first."}));
    var devs = t.devices || [t.device], on = chosenDevice(t.model), serving = servesOn(t.model);
    var radios = el("div", {role: "radiogroup", "aria-label": "Run " + t.model + " on"});
    devs.forEach(function (d) {
      var r = el("input", {type: "radio", name: "t-runon", value: d}); r.checked = !!on && BC.sameDevice(d, on);
      r.addEventListener("change", function () { if (r.checked) { st.useDev[t.model] = d; conf.hidden = true; cardAnswered(); renderAllTable(); } });
      radios.appendChild(el("label", {class: "check"}, [r, " ", el("code", {text: d}), BC.has(serving) && BC.sameDevice(d, serving) ? el("span", {class: "muted small", text: " in use"}) : null]));
    });
    radios.addEventListener("change", updateSave);
    if (!st.cfg || configModel(t.model)) kids.push(el("h3", {text: "Run " + t.model + " on"}), radios);
    kids.push(el("p", {class: "small muted", id: "t-bi"}));
    box.replaceChildren.apply(box, kids);
    updateSave();
    btn.addEventListener("click", function () {
      var pairs = [["profile", t.device + "|" + st.t.toFixed(2) + "|" + t.model]];
      var to = newDevice(t.model), sug = !!t.suggested && t.suggested.threshold.toFixed(2) === st.t.toFixed(2);
      if (to) pairs.push(["use", to + "|" + t.model]);
      var why = t.confirm ? [cap(t.lowConfidence || "This pick rests on little data.")] : [];
      if (sug && t.trainedOn) why.push(cap(t.trainedOn) + ".");
      if (why.length) {
        conf.hidden = false;
        conf.replaceChildren(el("p", {text: why.join(" ") + " Save " + fmt.n2(st.t) + " anyway?"}));
        var yes = el("button", {type: "button", text: "Save anyway"}), no = el("button", {type: "button", class: "secondary", text: "Cancel"});
        yes.addEventListener("click", function () { conf.hidden = true; post(pairs, "Saved.", resultBox, [btn], sug).then(cardAnswered); });
        no.addEventListener("click", function () { conf.hidden = true; cardAnswered(); $("t-save-btns").firstChild.focus(); });
        conf.appendChild(el("div", {class: "actions"}, [yes, no])); yes.focus();
        return;
      }
      conf.hidden = true; // a question about the value before is over
      post(pairs, "Saved.", resultBox, [btn], sug).then(cardAnswered);
    });
  }

  // What follows the slider: the button's value, the bar's line and the card's Blue Iris line.
  function updateSave() {
    var t = st.tune, btn = $("t-save-one"), bi = $("t-bi");
    if (!t || !btn) return;
    btn.textContent = "Save " + fmt.n2(st.t) + " for " + t.model + " on " + t.device;
    PrismDom.say($("t-save-line"), t.savable ? "" : "alert", BC.saveLine(t, servesOn(t.model), st.t, newDevice(t.model)));
    bi.textContent = "Blue Iris: set the cameras that use " + t.model + " to a minimum confidence of " + Math.round(st.t * 100) + "% or lower.";
  }

  // ---- all models and devices ------------------------------------------------------------------------
  // The row's own suggestion (its Tune view's, from the server), or null.
  function pickOf(r) { return st.picks.filter(function (p) { return p.model === r.model && BC.sameDevice(p.device, r.device); })[0] || null; }
  // Why Save all leaves the row alone (null: it saves it).
  function notSavable(r) {
    var p = pickOf(r);
    if (p && p.notSavable) return p.notSavable;
    // Removed since the results were read: one such name would make the server refuse the whole save.
    if (st.cfg && !configModel(r.model)) return "not savable: this model is no longer in the config";
    if (!p || !BC.has(p.threshold)) return "not savable: no suggestion";
    return p.trainedOn || null; // the card can save it, after a question
  }
  function renderAllTable() {
    $("t-all-confirm").hidden = true; // it asks about the table before
    var rows = (st.compare && st.compare.rows) || [], tbl = $("t-all");
    var head = el("tr", {}, [["Model", "model"], ["Device", "device"], ["Saved", "saved", 1], ["Suggested", "sug", 1], ["Goal now → new", "goal", 1], ["FA/100 now → new", "fa", 1], ["Run on", "-"]].map(function (h) {
      var c = el("th", {scope: "col", class: h[2] ? "num" : null, text: h[0], "data-sort-col": h[1]}); if (h[1] === "-") c.setAttribute("data-sort-off", ""); return c;
    }));
    var body = el("tbody", {}, rows.map(function (r) {
      var p = pickOf(r) || {}, a = p.atSaved || {}, b = p.atSuggested || {}, no = notSavable(r), alone = no && no === p.trainedOn, f = r.flags || {};
      var name = el("span", {}, [el("button", {type: "button", class: "link-like", text: r.model})]);
      name.firstChild.addEventListener("click", function () { st.model = r.model; st.device = r.device; loadTune(); window.scrollTo({top: 0, behavior: window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth"}); });
      // What the row's Suggested cell does not say: where it trained, why it is not saved, and too little data for its own pick.
      BC.rowChips({flags: {trainedHere: f.trainedHere, trainedOnShare: f.trainedOnShare, unknownSeen: f.unknownSeen, notSavable: alone ? null : no, savedAlone: alone ? no : null, lowConfidence: p.lowConfidence}}).forEach(function (c) { var t = el("button", {type: "button", class: "term " + c.cls, "data-tip": c.tip, "aria-expanded": "false"}); t.textContent = c.text; name.appendChild(document.createTextNode(" ")); name.appendChild(t); });
      var radio = el("input", {type: "radio", name: "use-" + r.model, value: r.device, "aria-label": "Run " + r.model + " on " + r.device});
      var on = chosenDevice(r.model); radio.checked = !!on && BC.sameDevice(on, r.device);
      radio.addEventListener("change", function () { if (radio.checked) { st.useDev[r.model] = r.device; $("t-all-confirm").hidden = true; if (st.tune && st.tune.model === r.model) renderSave(); } });
      var current = st.tune && st.tune.model === r.model && BC.sameDevice(st.tune.device, r.device);
      return el("tr", {class: current ? "top" : null, "data-best": String(r.position || 0)}, [
        el("td", {class: "bn-lead rc-title", "data-label": "Model"}, [name]),
        el("td", {"data-label": "Device"}, [el("code", {text: r.device})]),
        el("td", {class: "num", "data-label": "Saved", text: fmt.n2(p.saved)}),
        el("td", {class: "num", "data-label": "Suggested", text: fmt.n2(p.threshold) + (BC.rangeText(p.plateau) ? " (" + BC.rangeText(p.plateau) + ")" : "")}),
        el("td", {class: "num", "data-label": "Goal now → new", text: fmt.n2(a.value) + " → " + fmt.n2(b.value)}),
        el("td", {class: "num", "data-label": "FA/100 now → new", text: fmt.n1(a.fa100) + " → " + fmt.n1(b.fa100)}),
        el("td", {"data-label": "Run on"}, [st.cfg && !configModel(r.model) ? "-" : el("label", {class: "bn-radio-cell"}, [radio])])
      ]);
    }));
    tbl.replaceChildren(el("thead", {}, [head]), body);
    PrismSort.apply(tbl);
  }
  function saveAll(useDevices, includeLow) {
    var rows = (st.compare && st.compare.rows) || [], pairs = [], skipped = [], low = [];
    rows.forEach(function (r) {
      var no = notSavable(r), p = pickOf(r);
      if (no) { skipped.push(r.model + " on " + r.device + " (" + no + ")"); return; }
      if (p.lowConfidence && !includeLow) { low.push(r); return; }
      pairs.push(["profile", r.device + "|" + p.threshold.toFixed(2) + "|" + r.model]);
    });
    // A chosen device without a row here (chosen on other images, or on the card) shows nowhere in
    // the table: named, not posted.
    if (useDevices) Object.keys(st.useDev).forEach(function (m) {
      var to = newDevice(m); if (!to) return;
      if (rows.some(function (r) { return r.model === m && BC.sameDevice(r.device, to); })) pairs.push(["use", to + "|" + m]);
      else skipped.push(to + " as the device of " + m + " (not measured on these images)");
    });
    return {pairs: pairs, skipped: skipped, low: low};
  }
  function doSaveAll(useDevices, button) {
    var box = $("t-result"), conf = $("t-all-confirm");
    if (tableSet() !== st.set) { say(box, "The table of these images is still loading: save once it shows.", "error"); return; }
    // What the question is about is what its answer saves.
    var plan = saveAll(useDevices, false), whole = saveAll(useDevices, true);
    var go = function (p) {
      conf.hidden = true;
      if (!p.pairs.length) { say(box, "Nothing to save: " + (p.skipped.join("; ") || "no suggestion") + ".", "error"); return; }
      post(p.pairs, "Saved.", box, [$("t-save-all"), $("t-save-conf")], true).then(function (j) {
        if (j && j.success && p.skipped.length) box.firstChild.appendChild(el("span", {class: "small", text: " Not saved: " + p.skipped.join("; ") + "."}));
      });
    };
    if (plan.low.length) {
      $("t-all-confirm-text").textContent = plan.low.length + " suggestion" + (plan.low.length === 1 ? " rests" : "s rest") + " on too little data (" + plan.low.map(function (r) { return r.model + " on " + r.device; }).join(", ") + "). Save " + (plan.low.length === 1 ? "it" : "them") + " too?";
      conf.hidden = false;
      $("t-all-yes").onclick = function () { go(whole); };
      $("t-all-skip").onclick = function () { go(plan); };
      $("t-all-no").onclick = function () { conf.hidden = true; button.focus(); };
      $("t-all-yes").focus();
      return;
    }
    go(plan);
  }
  $("t-save-all").addEventListener("click", function () { doSaveAll(true, $("t-save-all")); });
  $("t-save-conf").addEventListener("click", function () { doSaveAll(false, $("t-save-conf")); });

  // ---- the whole view ---------------------------------------------------------------------------------
  function renderTune() { if (!st.tune) return; slider.min = String(Math.round(st.tune.grid[0].threshold * 100)); slider.max = String(Math.round(st.tune.grid[st.tune.grid.length - 1].threshold * 100)); drawChart(); setT(st.t, false); renderSave(); }
  function renderAll() { renderSelects(); renderAllTable(); }
  function refresh() {
    // Saved values changed: the tune view's saved line and the table follow.
    loadSet(false);
    PB.getJSON(api("/v1/benchmark/tune", {model: st.model, device: st.device, set: st.set})).then(function (j) {
      // Only onto the same combo and set, and never over a choice still loading.
      if (j.success && st.tune && !tuneLoads.busy() && j.tune.model === st.tune.model && j.tune.device === st.tune.device && j.tune.set === st.tune.set) { st.tune = j.tune; drawChart(); setT(st.t, false); redrawCard(); }
    });
  }
  // Where the models are set to run and run: only a change of it redraws the card and the table.
  function placesOf(p) { return JSON.stringify(((p && p.models) || []).map(function (m) { return [m.name, m.enabled, m.resolvedDevice, m.running && m.running.device]; })); }
  PrismLive.onConfig(function (p) {
    var same = st.cfg && placesOf(st.cfg) === placesOf(p); st.cfg = p;
    noteDisabled();
    if (same) return;
    if (st.tune) redrawCard();
    if (st.compare) renderAllTable();
  });
  var rt = null, lastW = 0;
  window.addEventListener("resize", function () {
    clearTimeout(rt);
    rt = setTimeout(function () { var w = $("t-chart").clientWidth; if (st.tune && Math.abs(w - lastW) > 8) { lastW = w; drawChart(); } }, 150);
  });
  S.onView(function (why) { if (why === "run" || why === "rescore") loadSet(true); });
  if (!bodyEl.hidden) start();
})();
