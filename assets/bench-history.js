// Blue Onyx Prism: Benchmark History (templates/benchmark/history.html; after bench-charts.js and
// bench-shell.js). One model across runs, from GET /v1/benchmark/history[?model=]: the runs (pin a
// baseline: POST /v1/benchmark/history/pin; delete one, asked in the page:
// POST /v1/benchmark/history/delete), two runs compared (GET /v1/benchmark/history/compare:
// always read from the earlier to the later, whichever is A, as the server judges it) and the trend
// of the goal metric (with its interval), p95 or the saved threshold on one device; runs not
// comparable with the newest (`history/compare.rs` `comparable`: images, labels, hardware,
// runtimes, a device in common) are hollow and marked "not comparable", as is a goal metric of
// another goal (`otherGoal`) and one scored on other images or labels (`otherLabels`, the reason: the
// speed of that run still compares, so its p95 is not hollow; nor is the saved threshold, which is a
// setting of the run). A run without the shown device has no figure; its saved threshold
// counts for the one device it was recorded for (`threshold.device`), not named in some old runs. Opens on `?model=`, else
// the default model (`defaultModel`), else the model with the newest run
// (BenchCore.historyModel). A / B open on the server's `pairs` (the newest comparable pair), else
// the newest run against the pinned baseline or the run before it.
(function () {
  "use strict";
  var BC = window.BenchCore, PB = window.PrismBench, S = window.BenchShell, C = PB.charts, el = PB.el, fmt = BC.fmt;
  if (!S || !C) return;
  var $ = function (id) { return document.getElementById(id); };
  var params = new URLSearchParams(location.search);
  var st = {model: params.get("model") || "", entries: [], comp: [], a: null, b: null, device: params.get("device") || "", models: []};
  // The history and the A / B comparison: the latest request wins (PrismPoll.latest).
  var loads = PrismPoll.latest(), abLoads = PrismPoll.latest();
  function say(text, kind) { PrismDom.say($("h-msg"), kind, text); }
  function when(ts) { return window.PrismTime && PrismTime.when ? PrismTime.when(ts) : String(ts || "").replace("T", " ").slice(0, 16); }
  function day(ts) { return window.PrismTime && PrismTime.date ? PrismTime.date(ts) : String(ts || "").slice(0, 10); }
  function devOf(e) {
    return (e.devices || []).filter(function (x) { return BC.sameDevice(x.device, st.device); })[0] || null;
  }
  function comparable(e) { var c = st.comp.filter(function (x) { return x.run_id === e.run_id; })[0]; return c ? c : {comparable: true, reasons: []}; }
  // The goal of the run's goal metric on the shown device when it is another than the newest one's.
  function otherGoal(e) { var d = devOf(e), o = comparable(e).otherGoal; return (d && o && o[d.device]) || null; }

  function load() {
    var t = loads.begin();
    return PB.getJSON("/v1/benchmark/history", t.init).then(function (j) {
      if (!t.wins(j)) return; // a newer load took its place
      if (!j.success) {
        $("h-error").textContent = (j.message || j.error || "The history did not load.") + " Reload the page to try again."; $("h-error").hidden = false;
        // The skeleton gives way (a table of an earlier load stays).
        if (!st.all) $("h-runs").replaceChildren(el("tbody", {}, [el("tr", {}, [el("td", {text: "Not loaded."})])]));
        return;
      }
      $("h-error").hidden = true;
      st.all = j; st.models = Object.keys(j.models || {});
      st.model = BC.historyModel(st.models, j.models || {}, st.model, j.defaultModel);
      choose();
    });
  }
  // The chosen model's runs out of the last answer.
  function choose() {
    var j = st.all || {models: {}, comparability: {}};
    st.entries = st.model ? (j.models[st.model] || []) : [];
    st.comp = st.model ? ((j.comparability || {})[st.model] || []) : [];
    var devs = [];
    st.entries.forEach(function (e) { (e.devices || []).forEach(function (d) { if (!devs.some(function (x) { return BC.sameDevice(x, d.device); })) devs.push(d.device); }); });
    if (!st.device || !devs.some(function (x) { return BC.sameDevice(x, st.device); })) st.device = devs[0] || "";
    st.devices = devs;
    var pinned = st.entries.filter(function (e) { return e.pinned; })[0];
    var known = function (id) { return st.entries.some(function (e) { return e.run_id === id; }); };
    var pair = st.model ? (j.pairs || {})[st.model] : null;
    if (!known(st.a) || !known(st.b) || st.a === st.b) {
      // A run that went (deleted, another model) chooses the pair again.
      if (pair && known(pair.a) && known(pair.b)) { st.a = pair.a; st.b = pair.b; }
      else {
        if (!known(st.a)) st.a = st.entries[0] ? st.entries[0].run_id : null;
        if (!known(st.b) || st.b === st.a) st.b = pinned && pinned.run_id !== st.a ? pinned.run_id : st.entries[1] ? st.entries[1].run_id : null;
      }
    }
    render();
  }
  function render() {
    var ms = $("h-model");
    ms.replaceChildren.apply(ms, (st.models.length ? st.models : [st.model]).filter(Boolean).map(function (m) { var o = el("option", {value: m, text: m}); o.selected = m === st.model; return o; }));
    if (!st.model) ms.replaceChildren(el("option", {value: "", text: "No history yet"}));
    var dsel = $("h-device");
    dsel.replaceChildren.apply(dsel, (st.devices || []).map(function (d) { var o = el("option", {value: d, text: d}); o.selected = BC.sameDevice(d, st.device); return o; }));
    renderRuns(); renderAB(); renderTrend();
    if (history.replaceState) { var p = new URLSearchParams(location.search); if (st.model) p.set("model", st.model); if (st.device) p.set("device", st.device); history.replaceState(null, "", location.pathname + "?" + p.toString()); }
  }
  function renderRuns() {
    var t = $("h-runs");
    if (!st.entries.length) { t.replaceChildren(el("tbody", {}, [el("tr", {}, [el("td", {text: "No runs recorded for this model yet: a benchmark run records one."})])])); return; }
    // A column no run has a value in is left out (the goal metric when no run had labelled images).
    var noGoal = BC.blankColumn(st.entries.map(function (e) { var d = devOf(e); return d && d.goal ? d.goal.value : null; }));
    var noP95 = BC.blankColumn(st.entries.map(function (e) { var d = devOf(e); return d ? d.total_p95_ms : null; }));
    var goalName = "Goal metric";
    var g0 = st.entries.map(devOf).filter(function (d) { return d && d.goal; })[0];
    if (g0 && g0.goal.optimize_for) goalName = "Goal (" + g0.goal.optimize_for + ")";
    var head = el("tr", {}, [el("th", {scope: "col", "data-sort-col": "when", text: "When"}), el("th", {scope: "col", "data-sort-col": "images", text: "Images"}), el("th", {scope: "col", "data-sort-col": "devices", text: "Devices"}),
      noGoal ? null : el("th", {scope: "col", class: "num", "data-sort-col": "goal", "data-sort-first": "desc", text: goalName + " (" + (st.device || "device") + ")"}), noP95 ? null : el("th", {scope: "col", class: "num", "data-sort-col": "p95", text: "p95 (" + (st.device || "device") + ")"}),
      el("th", {scope: "col", "data-sort-off": ""}, [el("span", {class: "sr-only", text: "Actions"})])]);
    var newest = st.entries[0] && st.entries[0].run_id;
    var rows = st.entries.map(function (e, i) {
      var d = devOf(e), c = comparable(e), g = d && d.goal, other = g ? otherGoal(e) : null;
      var chips = [];
      if (e.run_id === newest) chips.push(el("span", {class: "chip same", text: "newest"}));
      if (e.pinned) chips.push(el("span", {class: "chip ok", text: "pinned baseline"}));
      if (!c.comparable) { var b = el("button", {type: "button", class: "term chip warn", "data-tip": "Not comparable with the newest run: " + (c.reasons || []).join("; "), "aria-expanded": "false"}); b.textContent = "not comparable"; chips.push(b); }
      // Its speed compares: a neutral chip, not the warning of a run that does not compare at all.
      else if (c.otherLabels) { var l = el("button", {type: "button", class: "term chip", "data-tip": "Accuracy is not compared with the newest run: " + c.otherLabels + ". Speed still compares.", "aria-expanded": "false"}); l.textContent = "other labels"; chips.push(l); }
      var lead = el("td", {class: "bn-lead rc-title", "data-label": "When", "data-v": e.timestamp}, [el("time", {datetime: e.timestamp, text: when(e.timestamp)})]);
      chips.forEach(function (x) { lead.appendChild(document.createTextNode(" ")); lead.appendChild(x); });
      var pin = el("button", {type: "button", class: "small secondary", text: e.pinned ? "Unpin" : "Pin", "aria-label": (e.pinned ? "Unpin" : "Pin") + " the run of " + when(e.timestamp)});
      pin.addEventListener("click", function () { act(pin, "/v1/benchmark/history/pin", {model: st.model, run_id: e.run_id, pinned: e.pinned ? "0" : "1"}); });
      // Delete sits in the row's menu (in place: the table scrolls sideways in its box) and asks first.
      var del = el("button", {type: "button", class: "small danger", text: "Delete run…"});
      var menu = el("details", {class: "row-menu in-place"}, [el("summary", {"aria-label": "More actions for the run of " + when(e.timestamp), text: "…"}), el("div", {class: "row-menu-items"}, [del])]);
      del.addEventListener("click", function () { menu.open = false; askDelete(e, del, menu.querySelector("summary")); });
      var s = e.settings || {};
      return el("tr", {"data-best": String(i + 1)}, [lead,
        el("td", {"data-label": "Images", text: (s.datasets || []).join(", ") + (s.images ? " · " + fmt.int(s.images) : "")}),
        el("td", {"data-label": "Devices", text: (e.devices || []).map(function (x) { return x.device; }).join(", ")}),
        noGoal ? null : el("td", {class: "num", "data-label": goalName, "data-v": g && !other ? String(g.value) : ""}, [fmt.n2(g && g.value), g && BC.has(g.low) ? el("span", {class: "bn-ci", text: fmt.ci(g)}) : null, other ? el("span", {class: "muted small", text: " for " + other}) : null]),
        noP95 ? null : el("td", {class: "num", "data-label": "p95", "data-v": d && BC.has(d.total_p95_ms) ? String(d.total_p95_ms) : "", text: fmt.ms(d && d.total_p95_ms)}),
        el("td", {class: "rc-action", "data-label": ""}, [pin, " ", menu])]);
    });
    t.replaceChildren(el("thead", {}, [head]), el("tbody", {}, rows));
    PrismSort.apply(t);
  }
  function act(button, url, fields) {
    button.disabled = true; say("Saving…");
    PB.post(url, new URLSearchParams(fields)).then(function (j) {
      say(j.message || j.error || (j.success ? "Done." : "Not changed."), j.success ? "ok" : "error");
      button.disabled = false;
      if (j.success) load();
    });
  }
  // The model and run are the ones asked about, taken now: the question goes when the model or
  // A / B changes (closeAsk), and its yes never deletes another model's run of the same id.
  // `back` takes the focus again on "Keep it" (the row menu's button: the menu closed).
  function askDelete(e, button, back) {
    var box = $("h-confirm"), model = st.model, runId = e.run_id;
    $("h-confirm-text").textContent = "Delete the run of " + when(e.timestamp) + " of " + model + " from the history? The current results do not change.";
    box.hidden = false;
    $("h-confirm-yes").onclick = function () { box.hidden = true; act(button, "/v1/benchmark/history/delete", {model: model, run_id: runId}); };
    $("h-confirm-no").onclick = function () { box.hidden = true; (back || button).focus(); };
    $("h-confirm-yes").focus();
  }
  function closeAsk() { $("h-confirm").hidden = true; }

  // ---- A / B -------------------------------------------------------------------------------------
  var VERDICT = {better: ["ok", "clearly better"], worse: ["bad", "worse"], same: ["same", "within noise"], not_comparable: ["warn", "not comparable"]};
  var NAMES = {goal: "Goal metric", p50_ms: "p50", burst_p95_ms: "Burst p95", infer_p50_ms: "Inference p50", fps: "Images per second", ap50: "AP50", ap50_95: "AP50-95", roc_auc: "ROC AUC", precision: "Precision", recall: "Recall", f1: "F1", person_false_alerts: "Person false alerts", threshold: "Suggested threshold", live_requests_per_min: "Live requests per minute"};
  // `run`, `device`: whose value it is (a burst nobody answered has no p95, but was sent).
  function valueText(metric, v, run, device) {
    if (!BC.has(v)) {
      var d = metric === "burst_p95_ms" && (run.devices || []).filter(function (x) { return BC.sameDevice(x.device, device); })[0];
      return d && d.burst_requests > 0 ? "no answer" : "-";
    }
    if (/_ms$/.test(metric)) return fmt.ms(v);
    if (metric === "fps") return fmt.n1(v) + " /s";
    if (metric === "person_false_alerts") return fmt.pct(v);
    return fmt.n2(v);
  }
  function renderAB() {
    var a = $("h-a"), b = $("h-b"), opts = function (sel, on) {
      sel.replaceChildren.apply(sel, st.entries.map(function (e) { var o = el("option", {value: e.run_id, text: BC.runLabel(e, when(e.timestamp))}); o.selected = e.run_id === on; return o; }));
    };
    opts(a, st.a); opts(b, st.b);
    var t = $("h-ab"), sum = $("h-ab-summary");
    if (!st.a || !st.b || st.a === st.b) { abLoads.stop(); t.replaceChildren(); t.hidden = true; sum.textContent = st.entries.length < 2 ? "One run so far: a second run compares here." : "Choose two different runs."; return; }
    var ea = st.entries.filter(function (e) { return e.run_id === st.a; })[0], eb = st.entries.filter(function (e) { return e.run_id === st.b; })[0];
    var later = ea.timestamp >= eb.timestamp ? ea : eb, earlier = later === ea ? eb : ea;
    sum.textContent = "Loading…";
    var ticket = abLoads.begin();
    PB.getJSON("/v1/benchmark/history/compare?model=" + encodeURIComponent(st.model) + "&a=" + encodeURIComponent(earlier.run_id) + "&b=" + encodeURIComponent(later.run_id), ticket.init).then(function (j) {
      if (!ticket.wins(j)) return; // A, B or the model changed since
      if (!j.success) { sum.textContent = (j.message || j.error || "Not compared.") + " Reload the page."; return; }
      var ch = j.changes, from = "Earlier (" + (earlier === ea ? "A" : "B") + ")", to = "Later (" + (later === ea ? "A" : "B") + ")";
      // One line: the server's summary, or why the two runs do not compare.
      sum.textContent = ch.comparable ? (ch.summary || "") : "Not comparable with the earlier run: " + ((ch.reasons || []).join("; ") || "no reason recorded") + ".";
      var head = el("tr", {}, ["What", "Device", from, to, "Change", "Why"].map(function (h, i) { return el("th", {scope: "col", class: i >= 2 && i <= 4 ? "num" : null, text: h}); }));
      var rows = (ch.metrics || []).map(function (m) {
        var d = BC.has(m.before) && BC.has(m.after) ? m.after - m.before : null;
        // The live load is no result, and "same" says nothing where a run has no value.
        var v = m.metric === "live_requests_per_min" || (d === null && m.verdict === "same") ? null : VERDICT[m.verdict] || ["same", m.verdict];
        var dtext = d === null ? "-" : /_ms$/.test(m.metric) ? (d > 0 ? "+" : d < 0 ? "−" : "±") + fmt.ms(Math.abs(d)) : fmt.signed(d);
        return el("tr", {}, [el("td", {class: "bn-lead rc-title", "data-label": "What", text: NAMES[m.metric] || m.metric}), el("td", {"data-label": "Device"}, [m.device ? el("code", {text: m.device}) : "model"]),
          el("td", {class: "num", "data-label": from, text: valueText(m.metric, m.before, earlier, m.device)}), el("td", {class: "num", "data-label": to, text: valueText(m.metric, m.after, later, m.device)}),
          el("td", {class: "num", "data-label": "Change"}, v ? [dtext + " ", el("span", {class: "chip " + v[0], text: v[1]})] : [dtext]), el("td", {class: "small", "data-label": "Why", text: m.why || "-"})]);
      });
      // Nothing measured in both runs: the sentence above says why, and no empty table (or its
      // frame) shows.
      if (rows.length) t.replaceChildren(el("thead", {}, [head]), el("tbody", {}, rows)); else t.replaceChildren();
      t.hidden = !rows.length;
    });
  }
  $("h-a").addEventListener("change", function (e) { st.a = e.target.value; closeAsk(); renderAB(); });
  $("h-b").addEventListener("change", function (e) { st.b = e.target.value; closeAsk(); renderAB(); });

  // ---- trend -------------------------------------------------------------------------------------
  function renderTrend() {
    var kind = $("h-metric").value, box = $("h-trend"), list = st.entries.slice().reverse();
    var pts = list.map(function (e, i) {
      var d = devOf(e), c = comparable(e), y = null, lo = null, hi = null, grade = kind === "goal" && !!d && !!d.goal && d.goal.optimize_for === "grade";
      var other = kind === "goal" ? otherGoal(e) : null, no = !c.comparable ? "not comparable" : other ? "another goal: " + other : kind === "goal" && c.otherLabels || "";
      if (kind === "goal" && d && d.goal) { y = d.goal.value; lo = d.goal.low; hi = d.goal.high; }
      else if (kind === "p95" && d) y = d.total_p95_ms;
      else if (kind === "conf" && e.threshold && BC.sameDevice(e.threshold.device, st.device)) y = e.threshold.configured;
      return {x: i, y: BC.has(y) ? y : null, low: lo, high: hi, grade: grade, hollow: !!no, no: no, label: when(e.timestamp) + ": " + (kind === "p95" ? fmt.ms(y) : fmt.n2(y)) + (no ? " (" + no + ")" : ""), ts: e.timestamp};
    });
    var have = pts.filter(function (p) { return BC.has(p.y); });
    if (!have.length) {
      // Why there is nothing to draw, and the one thing to do about it.
      var why = BC.trendEmpty(kind, st.entries, st.device, st.model || "this model"), p = el("p", {class: "bn-empty", text: why.text + " "});
      if (why.action === "run") p.appendChild(el("a", {href: "/benchmark/run", text: "Run a benchmark"}));
      else if (why.action === "p95") { var show = el("button", {type: "button", class: "small secondary", text: "Show p95 instead"}); show.addEventListener("click", function () { $("h-metric").value = "p95"; renderTrend(); }); p.appendChild(show); }
      box.replaceChildren(p); $("h-trend-table").replaceChildren(); return;
    }
    var ys = []; have.forEach(function (p) { ys.push(p.y); if (BC.has(p.low)) ys.push(p.low); if (BC.has(p.high)) ys.push(p.high); });
    var lo = Math.min.apply(null, ys), hi = Math.max.apply(null, ys), pad = (hi - lo) * 0.15 || (kind === "p95" ? hi * 0.2 || 10 : 0.05);
    // The axis ends where the figures can: a Grade runs from 0 to 4 points (another run's point can
    // be of another goal), Youden's J from -1, the rest from 0 to 1.
    var most = kind === "p95" ? Infinity : have.some(function (p) { return p.grade; }) ? 4 : 1;
    var y0 = Math.max(lo < 0 ? -1 : 0, lo - pad), y1 = Math.min(most, hi + pad);
    var name = kind === "goal" ? "Goal metric" : kind === "p95" ? "p95" : "Saved threshold", width = Math.min(1000, Math.max(300, box.clientWidth || 560));
    var svg = C.lineChart([{id: "t", label: name, cls: "ser-1", points: pts.filter(function (p) { return !p.hollow; })}, {id: "o", label: name + " (not comparable)", cls: "ser-1", noLine: true, points: pts.filter(function (p) { return p.hollow; })}], {
      title: name + " of " + st.model + " on " + st.device + " over its runs", desc: "One point per run, oldest left; bars are 95% intervals; hollow points do not compare with the newest run. The table below lists the values.",
      xMin: -0.4, xMax: Math.max(0.6, pts.length - 0.6), xTicks: BC.trendTicks(pts.length, Math.floor((width - 74) / 44)), xTickText: function (v) { var p = pts[Math.round(v)]; return p ? day(p.ts).slice(5) : ""; },
      yMin: y0, yMax: y1, yTicks: C.niceTicks(y0, y1, 4), yFmt: kind === "p95" ? function (v) { return fmt.ms(v); } : function (v) { return v.toFixed(2); },
      pointDots: true, bars: true, hover: "xy", xName: "run", yName: name, xHover: function (v) { var p = pts[Math.round(v)]; return p ? when(p.ts) : ""; }, yHover: kind === "p95" ? fmt.ms : fmt.n2,
      height: 220, avail: box.clientWidth, left: 58, width: width
    });
    box.replaceChildren(svg);
    var rows = pts.map(function (p) { return el("tr", {}, [el("td", {"data-label": "Run", text: when(p.ts)}), el("td", {class: "num", "data-label": name, text: kind === "p95" ? fmt.ms(p.y) : fmt.n2(p.y)}), el("td", {class: "num", "data-label": "95% interval", text: BC.has(p.low) ? fmt.n2(p.low) + "–" + fmt.n2(p.high) : "-"}), el("td", {"data-label": "Compares with the newest", text: p.no ? "no (" + p.no + ")" : "yes"})]); });
    $("h-trend-table").replaceChildren(el("table", {class: "bn-table rcards"}, [el("thead", {}, [el("tr", {}, ["Run", name, "95% interval", "Compares with the newest"].map(function (h, i) { return el("th", {scope: "col", class: i === 1 || i === 2 ? "num" : null, text: h}); }))]), el("tbody", {}, rows)]));
  }
  $("h-metric").addEventListener("change", renderTrend);
  $("h-device").addEventListener("change", function (e) { st.device = e.target.value; renderRuns(); renderTrend(); });
  $("h-model").addEventListener("change", function (e) { st.model = e.target.value; st.a = st.b = null; closeAsk(); choose(); });
  var rt = null;
  window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(renderTrend, 150); });
  S.onView(function (why) { if (why === "run") load(); });
  load();
})();
