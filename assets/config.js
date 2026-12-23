// Blue Onyx Prism: Config page (served from /static/; no inline scripts under the CSP).
// The Browse... buttons (model, classes, folders) are wired by /static/browse.js.
// Confirmation for large downloads and removals (without JS the button label shows the size), and
// for every save of this page while the settings file on disk is one the service cannot use, which
// the save replaces (PrismShell.saveQuestion; a copy is kept). A button that asks already asks both
// in one question. Delegated: the Resources section is re-rendered in place.
(function () {
  // The routes that write the config file (an export does with "Add exported models" ticked).
  var SAVES = ["/config", "/config/models", "/v1/models/add", "/v1/models/remove", "/v1/resources/add-to-config", "/v1/resources/remove"];
  var asked = null;
  function fileQuestion(form, by) {
    if (!form || (by && by.hasAttribute("data-restart"))) return null;
    var to = ((by && by.getAttribute("formaction")) || form.getAttribute("action") || "").split(/[?#]/)[0];
    var add = document.getElementById("export-add-to-config");
    var saves = SAVES.indexOf(to) >= 0 || (to === "/v1/resources/export" && !!add && add.checked);
    return saves ? PrismShell.saveQuestion(PrismLive.last()) : null;
  }
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest("button[data-confirm]");
    if (!b) return;
    var q = fileQuestion(b.form, b);
    asked = null;
    if (!confirm(b.dataset.confirm + (q ? "\n\n" + q : ""))) e.preventDefault();
    else if (q) asked = b;
  });
  // Capture: before the page's own submit handlers, after live.js's session check (on window), which
  // lets only the submit that goes on through.
  document.addEventListener("submit", function (e) {
    var q = fileQuestion(e.target, e.submitter), done = !!asked && asked === e.submitter;
    asked = null;
    if (!q || done || confirm(q)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
  }, true);
})();
// Force CPU disables the Device select (a disabled select is not submitted: the saved device stays).
(function () {
  var cb = document.getElementById("force-cpu"), sel = document.getElementById("device"), hint = document.getElementById("device-hint");
  function sync() { sel.disabled = cb.checked; hint.hidden = !cb.checked; }
  cb.addEventListener("change", sync);
})();
// The models JSON opens when the server rejected it.
(function () {
  var err = document.querySelector("p.error");
  if (err && /models/.test(err.textContent)) document.querySelector("details.advanced").open = true;
})();
// Resources: actions (Download, Remove, Add to config, Export, Cancel) post in place
// (PrismLive data-ajax forms); the section is then re-rendered from a fresh /config without
// moving the page, and /v1/resources is polled while something downloads or exports: progress
// updates in place, a row that changes state re-renders the section (no page reload).
(function () {
  var L = PrismLive, box = document.getElementById("resources"), sources = document.getElementById("model-sources");
  if (!window.fetch || !box) return;
  var boxes = [box, sources].filter(Boolean);
  var key = function (r) { return r.busy ? "busy" : r.state; };
  var swapping = null;
  function rowOf(id) { return box.querySelector('[data-id="' + CSS.escape(id) + '"]'); }
  // Replace the sections' content (Resources, and Add a model by path / Local models) with the
  // fresh page's, keeping scroll offsets, open <details> and the answers shown next to the buttons.
  function swapOne(doc, b) {
    var fresh = doc.getElementById(b.id);
    if (!fresh) return;
    var msgs = [];
    b.querySelectorAll(".action-msg").forEach(function (m) { var tr = m.closest("[data-id]"); msgs.push([tr ? tr.dataset.id : null, m]); });
    var st = L.view.capture(b);
    b.replaceChildren.apply(b, Array.prototype.slice.call(document.adoptNode(fresh).childNodes));
    L.view.restore(b, st);
    msgs.forEach(function (p) {
      var row = p[0] && b.querySelector('[data-id="' + CSS.escape(p[0]) + '"]');
      if (row) (row.tagName === "TR" ? row.lastElementChild : row).appendChild(p[1]);
      else { p[1].classList.add("section-msg"); b.querySelector("h2").after(p[1]); }
    });
  }
  function swap() {
    if (swapping) return swapping;
    swapping = fetch("/config", {cache: "no-store"}).then(function (r) { return r.text(); }).then(function (html) {
      var doc = new DOMParser().parseFromString(html, "text/html"), y = window.scrollY;
      boxes.forEach(function (b) { swapOne(doc, b); });
      var focusIn = boxes.some(function (b) { return document.activeElement && b.contains(document.activeElement); });
      if (Math.abs(window.scrollY - y) > 1 && !focusIn) window.scrollTo(window.scrollX, y);
    }).catch(function () {}).then(function () { swapping = null; watch(); });
    return swapping;
  }
  function tick() {
    return PrismFetch.send("/v1/resources", {cache: "no-store"}).then(function (a) {
      var j = a.body, changed = false;
      j.resources.forEach(function (r) {
        var row = rowOf(r.id);
        if (!row) return;
        var was = row.dataset.busy === "true" ? "busy" : row.dataset.state;
        if (was !== key(r)) { changed = true; return; }
        if (r.busy) {
          row.querySelector(".res-text").textContent = r.state_text;
          var bar = row.querySelector("progress");
          if (bar) { if (r.progress !== null && r.progress !== undefined) bar.value = r.progress; else bar.removeAttribute("value"); }
        }
      });
      // Chained after the poll's answer: still a poll (live.js).
      if (changed) return PrismPoll.background(swap);
    });
  }
  // Poll while a row is busy (PrismPoll: one request at a time, none while the tab is hidden, backs
  // off after a failure; it parks itself when no row is busy).
  var busyRows = function () { return !!box.querySelector('tr[data-busy="true"]'); };
  var poller = PrismPoll.create({run: tick, period: 1500, more: busyRows});
  function watch() {
    if (!busyRows()) poller.stop();
    else if (poller.state().parked) poller.kick();
  }
  boxes.forEach(function (b) { b.addEventListener("prism:action", function (e) {
    // A refused "Add a model by path" keeps what was typed.
    if (e.target.closest && e.target.closest("#resource-custom-model") && !(e.detail && e.detail.ok)) return;
    swap();
  }); });
  watch();
})();
// ---- Live config: refresh fields from GET /v1/config, keep and mark unsaved edits; a save
// writes the form as shown (last write wins).
(function () {
  var L = PrismLive;
  if (!window.fetch) return;
  var U = L.ui, $ = function (id) { return document.getElementById(id); };
  var serverForm = $("server"), card = $("models"), jsonForm = $("models-json-form");
  var pageRev = +$("cfg-title").dataset.revision, epoch = null, own = {}, resetAfter = null;
  U.markEdits(serverForm); U.markEdits(card); U.markEdits(jsonForm);
  function show(v) { return v === "" || v === null || v === undefined ? "global" : v === true ? "on" : v === false ? "off" : String(v); }
  function fmtThr(t) { return t === null || t === undefined ? "" : String(t); }
  var el = PrismDom.el;

  // Server form and the models JSON form: inputs/selects/checkboxes keyed by name. `reset` is
  // the form just saved (its fields take the server values) or null.
  function refreshServer(j, reset) {
    var view = j.forms.server.view;
    Object.keys(view).forEach(function (name) {
      var ctl = name === "models_json" ? jsonForm.elements[name] : serverForm.elements[name];
      if (!ctl || ctl.type === "hidden" || !ctl.tagName) return;
      if (reset === true || reset === ctl.form) { U.set(ctl, view[name]); U.note(ctl, null); ctl.classList.remove("edited"); return; }
      var describe = name === "models_json" ? function () { return "a newer models list (see the change banner)"; } : show;
      U.refresh(ctl, view[name], describe);
    });
    // Read-only settings (edited in the config file): no field to protect, just show the value.
    serverForm.querySelectorAll("input[data-view]").forEach(function (i) { var v = view[i.dataset.view]; if (v !== undefined) i.value = v; });
    var adv = $("models-json"), ta = jsonForm.elements.models_json;
    if (ta && ta.classList.contains("edited-conflict")) adv.open = true;
    var dev = $("device"), fc = $("force-cpu"); if (dev && fc) { dev.disabled = fc.checked; $("device-hint").hidden = !fc.checked; }
  }

  // ---- Threshold per device. The Threshold field is for the device the row's Device option
  // resolves to (option data-key; the hidden threshold_key.<model> field tells the server).
  // Switching the device shows that device's profile (data-thr), else fills in the benchmark's
  // best there (data-bench, marked as an edit: Save stores it as that device's profile), else
  // empty with the fallback as placeholder. Values typed per (model, device) are kept while
  // switching back and forth.
  var typed = {};
  function thrParts(tr) {
    return {sel: tr.querySelector("td.model-device select"), cell: tr.querySelector("td.model-thr"), input: tr.querySelector("input.thr-input"),
      key: tr.querySelector("input.thr-key"), hint: tr.querySelector(".thr-hint"), def: tr.querySelector("input.thr-default")};
  }
  // Same device: "openvino:gpu" == "openvino:gpu.0", "ort:cuda" == "ort:cuda:0".
  function devId(d) { return String(d || "").replace(/([.:])0$/, ""); }
  function lookup(map, key) {
    if (!map || !key) return null;
    if (Object.prototype.hasOwnProperty.call(map, key)) return map[key];
    var id = devId(key), k = Object.keys(map).find(function (x) { return devId(x) === id; });
    return k === undefined ? null : map[k];
  }
  function selectedOption(sel) { return sel && sel.selectedOptions && sel.selectedOptions[0]; }
  function fallbackOf(r) { return {value: r.cell.dataset.fallback || "", src: r.cell.dataset.fallbackSrc || ""}; }
  // The hint under the field: "empty = 0.38 model default · for openvino:cpu · benchmark's
  // threshold 0.34 [use]" (the placeholder holds the value alone).
  function thrHint(tr, prefilled) {
    var r = thrParts(tr), o = selectedOption(r.sel);
    if (!r.hint || !o) return;
    var key = r.key.value, bench = o.dataset.bench || "", thr = o.dataset.thr || "", fb = fallbackOf(r);
    r.hint.replaceChildren();
    if (fb.value) r.hint.append(el("span", "muted", "empty = " + fb.value + " " + fb.src));
    if (key) { var f = el("span", "muted", "for "); f.append(el("code", null, key)); r.hint.append(fb.value ? " · " : "", f); }
    if (!key || !bench) return;
    r.hint.append(" · ", el("span", "muted", "benchmark's threshold " + bench), " ");
    var effective = thr !== "" ? thr : fb.value;
    if (prefilled) r.hint.append(el("span", "muted", "for this device; Save to keep"));
    else if (effective !== "" && parseFloat(effective) === parseFloat(bench)) {
      var running = r.cell.dataset.runningThr, saved = o.defaultSelected;
      r.hint.append(el("span", "muted", saved && running !== "" && parseFloat(running) === parseFloat(bench) ? "in use" : "set"));
    } else {
      var b = el("button", "small secondary", "use"); b.type = "button"; b.dataset.useThreshold = bench; b.title = "Put " + bench + " in the threshold field (then save)"; r.hint.append(b);
    }
  }
  // The Device select is narrower than its longest options: its tooltip holds the chosen one in full.
  function deviceTitle(sel) {
    var o = selectedOption(sel);
    if (sel) sel.title = o ? o.textContent : "";
  }
  card.querySelectorAll("td.model-device select").forEach(deviceTitle);
  // Point the field at the selected option's device. `prefill`: a user's switch (fill in the
  // benchmark's best when the device has no profile); `keepValue`: leave the value (carried over
  // from an edit), only rebase the key, baseline and hint.
  function applyDevice(tr, prefill, keepValue) {
    var r = thrParts(tr), o = selectedOption(r.sel);
    deviceTitle(r.sel);
    if (!r.input || !r.key || !o) return;
    var key = o.dataset.key || "", thr = o.dataset.thr || "", bench = o.dataset.bench || "", fb = fallbackOf(r);
    var mem = typed[tr.dataset.model + "\n" + key], value = r.input.value;
    r.key.value = key;
    // Without a device the field edits the model's default (as older pages did).
    var base = key ? thr : (r.def ? r.def.defaultValue : "");
    r.input.defaultValue = base;
    var prefilled = false;
    if (keepValue) r.input.value = value;
    else if (mem !== undefined) r.input.value = mem;
    else if (prefill && key && thr === "" && bench !== "") { r.input.value = bench; prefilled = true; }
    else r.input.value = base;
    r.input.placeholder = fb.value;
    r.input.classList.toggle("edited", U.edited(r.input));
    if (r.def) r.def.disabled = !key;
    // A profile marked for removal on this device empties the field.
    var rm = key && tr.querySelector('input[name^="profile_remove."][value="' + CSS.escape(key) + '"]');
    if (rm && rm.checked && !keepValue) { r.input.value = ""; r.input.classList.toggle("edited", U.edited(r.input)); }
    thrHint(tr, prefilled);
  }
  // The profiles list under "Threshold per device" (rebuilt when the saved profiles changed;
  // boxes still listed keep their state unless `force`).
  function refreshProfiles(tr, m, force) {
    var list = tr.querySelector(".thr-profile-list"), none = tr.querySelector(".thr-profile-none"), sum = tr.querySelector(".thr-profiles summary");
    if (!list) return;
    var map = m.deviceThresholds || {}, keys = Object.keys(map).sort(), name = tr.querySelector("input.thr-input").name.slice("threshold.".length);
    var sig = keys.map(function (k) { return k + "=" + Number(map[k]).toFixed(2); }).join(",");
    if (list.dataset.sig === undefined) list.dataset.sig = Array.prototype.map.call(list.querySelectorAll("li"), function (li) { return li.dataset.device + "=" + li.dataset.thr; }).join(",");
    if (list.dataset.sig !== sig || force) {
      var checked = {};
      if (!force) list.querySelectorAll("input[type=checkbox]").forEach(function (c) { checked[c.value] = c.checked; });
      list.replaceChildren();
      keys.forEach(function (k) {
        var li = el("li"); li.dataset.device = k; li.dataset.thr = Number(map[k]).toFixed(2);
        var cb = el("input"); cb.type = "checkbox"; cb.name = "profile_remove." + name; cb.value = k; cb.checked = !!checked[k];
        var lab = el("label", "check small"); lab.append(cb, " remove");
        li.append(el("code", null, k), " " + Number(map[k]).toFixed(2) + " ", lab); list.append(li);
      });
      list.dataset.sig = sig;
    }
    if (none) none.hidden = keys.length > 0;
    if (sum) sum.textContent = "Threshold per device" + (keys.length ? " (" + keys.length + ")" : "");
  }
  // One row's threshold controls from the /v1/config model `m`.
  function refreshThreshold(tr, m, j, force) {
    var r = thrParts(tr);
    if (!r.input) return;
    if (force) Object.keys(typed).forEach(function (k) { if (k.indexOf(tr.dataset.model + "\n") === 0) delete typed[k]; });
    r.cell.dataset.fallback = m.fallback ? Number(m.fallback.value).toFixed(2) : j.globalThreshold.toFixed(2);
    r.cell.dataset.fallbackSrc = m.fallback ? m.fallback.source : "global";
    r.cell.dataset.runningThr = m.running.threshold === null || m.running.threshold === undefined ? "" : Number(m.running.threshold).toFixed(2);
    var fb = fallbackOf(r), byDev = (m.bench && m.bench.byDevice) || [];
    Array.prototype.forEach.call(r.sel.options, function (o) {
      // The saved option resolves to the device the model loaded on (auto, fallback).
      if (o.defaultSelected && m.thresholdKey) o.dataset.key = m.thresholdKey;
      var k = o.dataset.key || "", p = lookup(m.deviceThresholds, k);
      o.dataset.thr = p === null ? "" : Number(p).toFixed(2);
      o.dataset.src = p === null ? fb.src + " " + fb.value : "profile";
      var b = k && byDev.find(function (d) { return d.device === k || devId(d.device) === devId(k); });
      o.dataset.bench = b && b.best !== null && b.best !== undefined ? Number(b.best).toFixed(2) : "";
    });
    if (r.def) {
      if (force) { U.set(r.def, fmtThr(m.threshold)); U.note(r.def, null); r.def.classList.remove("edited"); }
      else U.refresh(r.def, fmtThr(m.threshold), show);
      r.def.placeholder = j.globalThreshold.toFixed(2);
    }
    refreshProfiles(tr, m, force);
    // The field: rebase on the selected device, then refresh it to the server's value there
    // (an unsaved edit is kept).
    var wasEdited = U.edited(r.input), before = r.input.value;
    applyDevice(tr, false, true);
    var key = r.key.value, v = key ? lookup(m.deviceThresholds, key) : m.threshold;
    v = v === null || v === undefined ? "" : String(v);
    if (force || !wasEdited) {
      U.set(r.input, v); U.note(r.input, null); r.input.classList.remove("edited");
      if (!force && !U.same(r.input, before, v)) U.flash(r.input);
    } else U.refresh(r.input, v, function (x) { return x === "" ? "none (" + fb.value + " " + fb.src + ")" : x; });
    thrHint(tr, false);
  }
  // Night model "same model" (@self): its threshold field shows beside the select.
  function nightThr(tr, focus) {
    var sel = tr.querySelector("td.model-night select"), thr = tr.querySelector("td.model-night input.night-thr");
    if (!sel || !thr) return;
    thr.hidden = sel.value !== "@self";
    if (focus && !thr.hidden && !thr.value) thr.focus();
  }
  card.addEventListener("change", function (e) {
    var t = e.target, tr = t.closest && t.closest("tr[data-model]");
    if (!tr) return;
    if (t.matches("td.model-device select")) applyDevice(tr, true, false);
    // A disabled model ticked to load stays in view whatever "Show disabled models" says.
    else if (t.matches("input[name=enabled]") && t.checked) tr.classList.remove("mc-off");
    else if (t.matches("td.model-night select")) nightThr(tr, true);
    else if (t.matches('input[name^="profile_remove."]')) {
      var r = thrParts(tr);
      if (t.value === r.key.value) { r.input.value = t.checked ? "" : r.input.defaultValue; r.input.classList.toggle("edited", U.edited(r.input)); thrHint(tr, false); }
    }
  });
  card.addEventListener("input", function (e) {
    var t = e.target, tr = t.closest && t.closest("tr[data-model]");
    if (!tr || !t.matches("input.thr-input")) return;
    typed[tr.dataset.model + "\n" + thrParts(tr).key.value] = t.value;
  });

  // Models card: rows keyed by model; a new or removed model re-renders the card. The SET of
  // models decides, never their order: the card may be sorted (sort.js), and a sorted card would
  // otherwise be fetched again on every poll.
  function refreshCard(j, force) {
    var rows = card.querySelectorAll("tbody tr[data-model]"), byKey = {};
    Array.prototype.forEach.call(rows, function (r) { byKey[r.dataset.model] = r; });
    var names = Object.keys(byKey).sort().join("\n");
    if (rows.length !== j.models.length || names !== j.models.map(function (m) { return m.key; }).sort().join("\n")) { reloadCard(force); return; }
    var upd = function (ctl, v) {
      if (force) { U.set(ctl, v); U.note(ctl, null); ctl.classList.remove("edited"); return; }
      U.refresh(ctl, v, show);
    };
    j.models.forEach(function (m) {
      var tr = byKey[m.key];
      upd(tr.querySelector("input[name=enabled]"), m.enabled);
      // An enabled model is never behind "Show disabled models".
      if (m.enabled) tr.classList.remove("mc-off");
      // The row menu's Remove: off while enabled, with the line saying why (in the menu).
      var rm = tr.querySelector("button.model-remove");
      if (rm) rm.disabled = m.enabled;
      var why = tr.querySelector(".mc-remove-why"); if (why) why.hidden = !m.enabled;
      var sel = tr.querySelector("td.model-device select");
      upd(sel, m.device || "");
      refreshThreshold(tr, m, j, force);
      var run = tr.querySelector("td.running"); run.className = "running rc-block st-" + m.running.stateClass;
      // "Failed" and its reason on one truncated line (opens to the full text; kept open across refreshes).
      // Running is said of enabled models only.
      var fail = m.enabled && m.running.stateClass === "fail" && m.running.detail ? m.running.detail : null, old = run.querySelector("details.run-detail");
      var keepOpen = !!(old && old.open && fail && old.querySelector("summary").textContent === fail);
      if (m.enabled) run.replaceChildren(el("span", "run-text", m.running.text)); else run.replaceChildren();
      if (fail) { var dt = el("details", "run-detail"), sm = el("summary", null, fail); sm.title = fail; dt.appendChild(sm); dt.open = keepOpen; run.appendChild(dt); }
      var badge = tr.querySelector(".pending-badge"); badge.hidden = !m.restartNeeded; badge.dataset.tip = m.reasons.join("; ");
      tr.classList.toggle("pending", m.restartNeeded);
      var bh = tr.querySelector(".bench-hint"); bh.replaceChildren();
      if (m.bench) {
        var rec = m.bench.recommended, used = rec && m.running.device === rec;
        var a = el("a", null, rec ? (m.bench.inUse ? "benchmark: " + rec + (used ? " (in use)" : " (configured; restart to use)") : "benchmark recommends " + rec) : "benchmark: no recommendation");
        a.href = m.bench.href; a.title = m.bench.recommendation; bh.append(el("br"), a);
      }
    });
    // Default radio group (one control).
    var radios = card.querySelectorAll("input[name=default_model]"), def = j.models.find(function (m) { return m.default; });
    var groupEdited = Array.prototype.some.call(radios, function (r) { return r.checked !== r.defaultChecked; });
    var defName = def ? def.name : null;
    if (force || !groupEdited) {
      var changed = false;
      radios.forEach(function (r) { var on = r.value === defName; if (r.checked !== on) changed = true; r.checked = on; r.defaultChecked = on; });
      if (changed && !force) radios.forEach(function (r) { if (r.checked) U.flash(r); });
    } else {
      var mine = Array.prototype.find.call(radios, function (r) { return r.checked; });
      if (mine && mine.value === defName) radios.forEach(function (r) { r.defaultChecked = r.checked; });
    }
    card.querySelector(".restart-now").hidden = !j.restartNeeded || !L.restartHelps(j);
    // Values a sort may use (Load, Default, Running, ...) changed: the user's sort again.
    var mt = card.querySelector("table.model-card");
    if (mt) PrismSort.apply(mt);
  }

  // Re-render the Models card from a fresh /config, carrying the user's unsaved edits over.
  function reloadCard(force) {
    fetch("/config", {cache: "no-store"}).then(function (r) { return r.text(); }).then(function (html) {
      var doc = new DOMParser().parseFromString(html, "text/html"), fresh = doc.getElementById("models");
      if (!fresh) return;
      var oldRows = {};
      card.querySelectorAll("tbody tr[data-model]").forEach(function (r) { oldRows[r.dataset.model] = r; });
      if (!force) card.querySelectorAll("[data-key]").forEach(function (c) {
        if (!U.edited(c)) return;
        var k = c.dataset.key, target = c.type === "radio" ? fresh.querySelector('[data-key="default"][value="' + CSS.escape(c.value) + '"]') : fresh.querySelector('[data-key="' + CSS.escape(k) + '"]');
        if (!target) return;
        if (c.type === "checkbox" || c.type === "radio") target.checked = c.checked; else target.value = c.value;
        target.classList.add("edited");
      });
      var st = L.view.capture(card), showOff = $("mc-show-off"), shown = !!(showOff && showOff.checked);
      card.replaceChildren.apply(card, Array.prototype.slice.call(document.adoptNode(fresh).childNodes));
      L.view.restore(card, st);
      // "Show N disabled models" stays as the user left it.
      if ($("mc-show-off")) $("mc-show-off").checked = shown;
      card.querySelectorAll("tbody tr[data-model]").forEach(function (r) {
        if (!oldRows[r.dataset.model]) U.flash(r);
        // A row the server lists as disabled whose Load box carries an unsaved tick stays with the
        // enabled ones: unticking Show must not hide an edit.
        var load = r.querySelector('input[name="enabled"]');
        if (load && load.checked) r.classList.remove("mc-off");
        // A carried-over device choice: point the threshold field at that device again.
        var sel = r.querySelector("td.model-device select");
        if (sel && U.edited(sel)) applyDevice(r, false, true);
        else deviceTitle(sel);
        nightThr(r, false);
      });
      noteUnsaved();
    }).catch(function () {});
  }

  function sourceLabel(s) { return s.charAt(0).toUpperCase() + s.slice(1); }
  function banner(j, since) {
    var news = (j.changes || []).filter(function (c) { return c.revision > since && !own[c.revision]; });
    if (!news.length) return;
    var box = $("live-banner"), list = box.querySelector("ul");
    if (!list || box.hidden) { box.replaceChildren(); box.append(el("strong", null, "Changed elsewhere \u2014 the page now shows the new values (your unsaved edits are kept and marked):")); list = el("ul"); box.append(list);
      var x = el("button", "small", "Dismiss"); x.type = "button"; x.addEventListener("click", function () { box.hidden = true; }); box.append(x); }
    news.forEach(function (c) {
      list.append(el("li", null, sourceLabel(c.source) + ": " + (c.summary || "no visible change") + " (revision " + c.revision + ", " + PrismTime.clock(c.time) + ")"));
      (c.fields || []).forEach(function (f) {
        var m = /^model:[^:]*:(.*)$/.exec(f.key);
        var row = m && card.querySelector('tr[data-model="' + CSS.escape(m[1]) + '"]');
        if (row) U.flash(row);
      });
    });
    box.hidden = false;
  }

  function pendingBox(j) {
    var box = $("pending-box"), ul = $("pending-list");
    ul.replaceChildren(); (j.pending.all || []).forEach(function (p) { ul.append(el("li", null, p)); });
    box.hidden = !j.restartNeeded;
    box.querySelector("[data-restart]").hidden = !L.restartHelps(j);
  }

  L.onConfig(function (j) {
    var reset = resetAfter && j.revision >= resetAfter.rev ? resetAfter.form : null;
    if (epoch !== null && j.epoch !== epoch) pageRev = 0;
    epoch = j.epoch;
    if (j.revision !== pageRev || reset) {
      refreshServer(j, reset === serverForm || reset === jsonForm ? reset : null);
      refreshCard(j, reset === card);
      banner(j, pageRev);
      pageRev = j.revision; $("cfg-rev").textContent = j.revision;
      if (reset) resetAfter = null;
    } else {
      // Same config: only the running state may have changed.
      refreshCard(j, false);
    }
    pendingBox(j);
    noteUnsaved();
  });

  // "use" next to the benchmark's best threshold.
  document.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest("[data-use-threshold]");
    if (!b) return;
    var tr = b.closest("tr"), input = tr.querySelector("input.thr-input");
    input.value = b.dataset.useThreshold; input.classList.toggle("edited", U.edited(input)); U.flash(input);
    if (tr.dataset.model) typed[tr.dataset.model + "\n" + thrParts(tr).key.value] = input.value;
  });

  // ---- Unsaved edits. The Models card and the Server form say "Unsaved changes" in their save
  // bars while a field differs from what the server holds; leaving the page or closing the tab
  // then asks (the browser's own prompt, as on the Review page). Tab switches stay in the page
  // and links that open a new tab leave nothing; a save in flight does not ask; a saved form
  // takes its values as the new baseline at once (the next poll then shows the server's).
  var saving = 0;
  function fields(form) {
    if (!form) return [];
    return Array.prototype.filter.call(form.elements, function (c) {
      return c.name && !c.disabled && /^(INPUT|SELECT|TEXTAREA)$/.test(c.tagName) && !/^(hidden|submit|button|reset|file|image)$/.test(c.type);
    });
  }
  function unsaved(form) { return fields(form).some(function (c) { return U.edited(c); }); }
  function commit(form) {
    fields(form).forEach(function (c) {
      if (c.type === "checkbox" || c.type === "radio") c.defaultChecked = c.checked;
      else if (c.tagName === "SELECT") Array.prototype.forEach.call(c.options, function (o) { o.defaultSelected = o.selected; });
      else c.defaultValue = c.value;
      c.classList.remove("edited");
    });
  }
  function noteUnsaved() {
    [card, serverForm].forEach(function (f) {
      var n = f && f.querySelector(".unsaved-note");
      if (n) n.hidden = !unsaved(f);
    });
  }
  // After the form's own handlers (the device switch fills the threshold field, "use" too).
  [card, serverForm, jsonForm].forEach(function (f) {
    if (f) ["input", "change", "click"].forEach(function (t) { f.addEventListener(t, function () { setTimeout(noteUnsaved, 0); }); });
  });
  window.addEventListener("beforeunload", function (ev) {
    if (saving || ![card, serverForm, jsonForm].some(unsaved)) return;
    ev.preventDefault(); ev.returnValue = "";
  });

  // ---- Drafts: unsaved edits across a discarded tab (phones discard background tabs, and
  // `beforeunload` does not run there). When the page goes out of view, the edited fields of the
  // Models card, the Server form and the models JSON are kept in sessionStorage (PrismDraft,
  // live.js) with the config revision the forms show. The next load puts them back only when the
  // first /v1/config answer is the same revision (same epoch): through `change` / `input` events,
  // so the page's own handlers run (the device switch rebases the threshold field, the save bars
  // say "Unsaved changes", leaving asks). Changed since: dropped, and the page says so. Fields
  // that no longer exist are counted in the notice. Password fields are never kept.
  var DRAFT = "config", draftDecided = false;
  function draftForms() { return [card, serverForm, jsonForm].filter(function (f) { return f && f.id; }); }
  // A field's key in its form: its name, plus the value for a checkbox or radio (`enabled` and
  // `default_model` repeat per model row), plus "#n" for a later field of the same key.
  function fieldKeys(form) {
    var seen = {}, out = [];
    fields(form).forEach(function (c) {
      if (c.type === "password") return;
      var k = c.name + (c.type === "checkbox" || c.type === "radio" ? "\u0000" + c.value : "");
      seen[k] = (seen[k] || 0) + 1;
      out.push([seen[k] > 1 ? k + "#" + seen[k] : k, c]);
    });
    return out;
  }
  function keepDraft() {
    if (!draftDecided) return;
    var forms = {}, any = false;
    draftForms().forEach(function (f) {
      var vals = {}, n = 0;
      fieldKeys(f).forEach(function (p) {
        var c = p[1];
        if (!U.edited(c)) return;
        vals[p[0]] = c.type === "checkbox" || c.type === "radio" ? c.checked : c.value; n++;
      });
      if (n) { forms[f.id] = vals; any = true; }
    });
    if (any) PrismDraft.save(DRAFT, {id: DRAFT, rev: epoch + ":" + pageRev, forms: forms});
    else PrismDraft.drop(DRAFT);
  }
  // Put the kept values back; returns how many fields were not found.
  function restoreDraft(saved) {
    var missing = 0;
    Object.keys(saved || {}).forEach(function (id) {
      var form = document.getElementById(id), vals = saved[id] || {};
      if (!form || draftForms().indexOf(form) < 0) { missing += Object.keys(vals).length; return; }
      var mapOf = function () { var m = {}; fieldKeys(form).forEach(function (p) { m[p[0]] = p[1]; }); return m; };
      var choice = function (c) { return c.type === "checkbox" || c.type === "radio" || c.tagName === "SELECT"; };
      // Choices first (a device switch rebases the threshold field and enables its default
      // field), then the typed values, found again among the fields that are enabled now.
      var map = mapOf(), typedKeys = [];
      Object.keys(vals).forEach(function (k) {
        var c = map[k];
        if (!c || !choice(c)) { typedKeys.push(k); return; }
        if (c.tagName === "SELECT") c.value = String(vals[k]); else c.checked = !!vals[k];
        c.dispatchEvent(new Event("change", {bubbles: true}));
      });
      map = mapOf();
      typedKeys.forEach(function (k) {
        var c = map[k];
        if (!c || choice(c)) { missing++; return; }
        c.value = String(vals[k]);
        c.dispatchEvent(new Event("input", {bubbles: true}));
        c.dispatchEvent(new Event("change", {bubbles: true}));
      });
      if (Object.keys(vals).length) say(form, "ok", "Restored your unsaved edits from before the page was closed. Save to keep them.");
    });
    return missing;
  }
  // The first answer decides (after the listener above has brought the forms to it).
  L.onConfig(function (j) {
    if (draftDecided) return;
    draftDecided = true;
    var d = PrismDraft.load(DRAFT), v = PrismDraft.verdict(d, DRAFT, j.epoch + ":" + j.revision);
    if (v === "none") return;
    PrismDraft.drop(DRAFT);
    var ids = d && d.forms ? Object.keys(d.forms) : [];
    if (v !== "restore") {
      ids.forEach(function (id) {
        var f = document.getElementById(id);
        if (f && draftForms().indexOf(f) >= 0) say(f, "error", "Your unsaved edits from before the page was closed were dropped: the configuration changed since.");
      });
      return;
    }
    var missing = restoreDraft(d.forms);
    if (missing) {
      var f0 = document.getElementById(ids[0]);
      if (f0 && draftForms().indexOf(f0) >= 0) say(f0, "ok", "Restored your unsaved edits from before the page was closed, except " + missing + " field(s) no longer on the page. Save to keep them.");
    }
    noteUnsaved();
  });
  window.addEventListener("pagehide", keepDraft);
  document.addEventListener("visibilitychange", function () { if (document.hidden) keepDraft(); });

  // Save without leaving the page: JSON answers shown next to the button.
  function msgOf(form) { return form.querySelector(".form-msg"); }
  function say(form, tone, text) { PrismDom.say(msgOf(form), tone, text); }
  // `by`: the clicked button, disabled while the request runs. `opts.url`: post there instead
  // of the form's action; `opts.keep`: the form keeps its unsaved edits (the answer is still
  // shown in it).
  function send(form, data, by, opts) {
    opts = opts || {};
    say(form, "muted", opts.url ? "working…" : "saving…");
    if (by) by.disabled = true;
    saving++;
    var done = function () { saving--; if (by) by.disabled = false; };
    return PrismFetch.send(opts.url || form.getAttribute("action").split("#")[0], {method: "POST", body: new URLSearchParams(data)})
      .then(function (a) {
        var j = a.body;
        done();
        // Not JSON (a proxy's error page): the server's status, not "did not answer".
        if (!j || typeof j !== "object") { say(form, "error", "Not saved: the server answered HTTP " + a.status + "; check the Logs page, then save again."); return; }
        if (!j.success) { say(form, "error", j.message); return; }
        own[j.revision] = true;
        if (!opts.keep) { commit(form); noteUnsaved(); }
        say(form, "ok", j.message);
        if (j.restarting) { say(form, "ok", j.message + " Restarting…"); L.restarting(); L.afterRestart(); return; }
        if (!opts.keep) resetAfter = {form: form, rev: j.revision};
        L.poll(true);
      })
      .catch(function (e) { done(); say(form, "error", "Not saved: the server did not answer (" + e + "); it may be restarting or stopped, so check that it runs and save again."); });
  }
  // Remove on a Models card row: its button belongs to the empty #model-remove form (so it is
  // not the card's default button); only `name` is sent, the answer shows in the card, the
  // other rows keep their unsaved edits (the card re-renders as the model list changed).
  var removeForm = $("model-remove");
  document.addEventListener("submit", function (e) {
    if (!removeForm || e.target !== removeForm) return;
    var by = e.submitter;
    e.preventDefault();
    if (!by || !by.name) return;
    var data = new FormData();
    data.append(by.name, by.value);
    send(card, data, by, {url: removeForm.getAttribute("action").split("#")[0], keep: true});
  });
  document.addEventListener("submit", function (e) {
    var form = e.target;
    if (form !== serverForm && form !== card && form !== jsonForm) return;
    var by = e.submitter;
    if (by && by.hasAttribute("data-restart")) { e.preventDefault(); L.restart(by); return; }
    e.preventDefault();
    var data = new FormData(form);
    if (by && by.name) data.append(by.name, by.value);
    send(form, data, by);
  });
})();
// Resources: groups are <details> (open when a row needs attention); a filter box hides the
// rows that do not match and opens the groups with hits; the export group's one "Add exported
// models to the config" box sets every export form's add_to_config on submit. The section is
// re-rendered in place (above), so the filter text and the box are kept here and re-applied.
(function () {
  var box = document.getElementById("resources");
  if (!box) return;
  var query = "", addExport = true;
  function groups() { return box.querySelectorAll("details.res-group"); }
  function apply() {
    var terms = query.toLowerCase().split(/\s+/).filter(Boolean), total = 0;
    groups().forEach(function (g) {
      var hits = 0;
      g.querySelectorAll("table.resources tbody tr").forEach(function (tr) {
        var text = tr.textContent.toLowerCase();
        var ok = terms.every(function (t) { return text.indexOf(t) >= 0; });
        tr.hidden = !ok; if (ok) hits++;
      });
      total += hits;
      if (terms.length) {
        if (g.dataset.wasOpen === undefined) g.dataset.wasOpen = g.open ? "1" : "";
        g.hidden = !hits; if (hits) g.open = true;
      } else {
        g.hidden = false;
        if (g.dataset.wasOpen !== undefined) { g.open = !!g.dataset.wasOpen; delete g.dataset.wasOpen; }
      }
    });
    var count = document.getElementById("res-filter-count"), none = document.getElementById("res-filter-none");
    if (count) count.textContent = terms.length ? total + (total === 1 ? " match" : " matches") : "";
    if (none) none.hidden = !terms.length || total > 0;
  }
  function wire() {
    var f = document.getElementById("res-filter"), cb = document.getElementById("export-add-to-config");
    if (f) { f.closest(".res-filter-row").hidden = false; if (f.value !== query) f.value = query; }
    if (cb) { cb.closest(".export-add-row").hidden = false; cb.checked = addExport; }
    if (query) apply();
  }
  box.addEventListener("input", function (e) {
    if (e.target && e.target.id === "res-filter") { query = e.target.value; apply(); }
  });
  box.addEventListener("change", function (e) {
    if (e.target && e.target.id === "export-add-to-config") addExport = e.target.checked;
  });
  // Capture phase: before the data-ajax handler builds the request from the form.
  document.addEventListener("submit", function (e) {
    var form = e.target;
    if (!form.matches || !form.matches("form.export")) return;
    var add = form.querySelector("input.export-add");
    if (add) add.value = addExport ? "1" : "0";
  }, true);
  if (window.MutationObserver) new MutationObserver(function (list) {
    if (list.some(function (m) { return m.target === box; })) wire();
  }).observe(box, {childList: true});
  // A link or #fragment to a row or group inside a closed group opens it; to a Models row behind
  // "Show N disabled models", it shows them (Home, Compare and Tune link `#mrow-<key>`; the
  // prefix is no other id's on the page).
  function reveal(hash) {
    var id = hash && hash.charAt(0) === "#" ? decodeURIComponent(hash.slice(1)) : "";
    var t = id && document.getElementById(id);
    var showOff = document.getElementById("mc-show-off");
    if (t && showOff && t.classList.contains("mc-off")) showOff.checked = true;
    for (var d = t && t.closest("details"); d; d = d.parentElement && d.parentElement.closest("details")) d.open = true;
  }
  document.addEventListener("click", function (e) {
    var a = e.target.closest && e.target.closest('a[href^="#"]');
    if (a) reveal(a.getAttribute("href"));
  });
  window.addEventListener("hashchange", function () { reveal(location.hash); });
  reveal(location.hash);
  wire();
})();
// Classes (class-picker.js): each Models card row's Classes cell shows that model's object filter
// ("3 of 80 · person, car, truck", "all", "global") and opens the picker over the model's classes
// in a dialog; the choice lands in the row's hidden `object_filter.<name>` field (`__global__` =
// no per-model filter, empty = all classes, else a comma list), saved with the card. The global
// Object filter field gets the picker over all models' classes. The class lists come from
// GET /v1/review/class-catalog; without it (or without <dialog>) the fields stay as they were.
(function () {
  var CP = window.ClassPicker, card = document.getElementById("models"), dlg = document.getElementById("class-dialog");
  if (!CP || !card || !dlg || typeof dlg.showModal !== "function" || !window.fetch) return;
  var CU = CP.util, GLOBAL = "__global__", catalog = null, picker = null, apply = null;
  var title = document.getElementById("class-dialog-title"), body = document.getElementById("class-dialog-body");
  var msg = document.getElementById("class-dialog-msg");
  var okBtn = document.getElementById("class-dialog-ok"), cancelBtn = document.getElementById("class-dialog-cancel");

  function modelOf(name) {
    var list = (catalog && catalog.models) || [];
    for (var i = 0; i < list.length; i++) if (list[i].name === name) return list[i];
    var low = String(name).toLowerCase();
    return list.filter(function (m) { return String(m.name).toLowerCase() === low; })[0] || null;
  }
  function valueNames(v) { return v === GLOBAL ? [] : CU.parseList(v); }

  // The one-line summary of a row, and a warning when a name is not a class of the model.
  function summarize(cell) {
    var input = cell.querySelector("input.of-value"), out = cell.querySelector(".of-summary");
    if (!input || !out) return;
    var v = input.value, m = modelOf(out.dataset.model), own = (m && m.classes) || [];
    var names = valueNames(v), unknown = own.length ? names.filter(function (n) { return own.indexOf(n) < 0; }) : [];
    out.textContent = v === GLOBAL ? "global" : CU.countText(names, own.length);
    out.classList.toggle("warn", unknown.length > 0);
    // Said in the cell, not only in a title (no hover on a phone): which names never match.
    var why = cell.querySelector(".of-unknown");
    if (!unknown.length) { if (why) why.remove(); }
    else {
      if (!why) { why = document.createElement("span"); why.className = "sub of-unknown"; cell.appendChild(why); }
      why.textContent = unknown.join(", ") + (unknown.length === 1 ? " is" : " are") + " not a class of this model, so " + (unknown.length === 1 ? "it" : "they") + " never match.";
    }
    var b = cell.querySelector("button.of-edit");
    if (b) b.hidden = !catalog;
  }
  function summarizeAll() { card.querySelectorAll("td.model-classes").forEach(summarize); }

  function close() { if (dlg.open) dlg.close(); }
  function say(t, bad) { PrismDom.say(msg, bad ? "error" : "", t); }

  // opts: {title, entries, selected, quickSets, own (names to check against), onApply(valueNames), onQuick(q)}
  function open(opts) {
    title.textContent = opts.title;
    say("");
    apply = opts.onApply;
    picker = CP.create(body, {
      entries: opts.entries, selected: opts.selected, mode: "full", allowAdd: true, quickSets: opts.quickSets,
      onQuick: function (q) { return opts.onQuick ? opts.onQuick(q, picker) : false; },
      onChange: check
    });
    function check(sel) {
      var unknown = opts.own && opts.own.length ? sel.filter(function (n) { return opts.own.indexOf(n) < 0; }) : [];
      okBtn.disabled = !sel.length;
      if (!sel.length) say("Pick at least one class, or choose All (every class) or Use global instead.", true);
      else if (unknown.length) say(unknown.join(", ") + (unknown.length === 1 ? " is" : " are") + " not a class of this model and never match.", true);
      else say("");
    }
    check(picker.getSelected());
    dlg.showModal();
  }
  okBtn.addEventListener("click", function () {
    if (!picker) return;
    var sel = picker.getSelected();
    if (!sel.length) return;
    var f = apply; close(); if (f) f(sel);
  });
  cancelBtn.addEventListener("click", close);

  function entriesFor(names) {
    var all = (catalog && catalog.entries) || [], keep = {};
    names.forEach(function (n) { keep[n] = true; });
    var list = all.filter(function (e) { return keep[e.name]; });
    return CU.mergeEntries(list, names).map(function (e) { e.in_list = true; return e; });
  }

  // A model row's Choose... button.
  card.addEventListener("click", function (e) {
    var b = e.target.closest && e.target.closest("button.of-edit");
    if (!b || !catalog) return;
    var cell = b.closest("td.model-classes"), input = cell.querySelector("input.of-value"), name = b.dataset.model;
    var m = modelOf(name) || { name: name, classes: [] }, own = m.classes || [];
    var current = valueNames(input.value);
    var entries = entriesFor(own.concat(current));
    var finish = function (v) { input.value = v; summarize(cell); cell.classList.add("edited"); };
    open({
      title: "Classes of " + name,
      entries: entries, selected: current, own: own,
      quickSets: CU.modelQuickSets(catalog, name),
      onApply: function (sel) { finish(sel.join(",")); },
      onQuick: function (q) {
        if (q.global) { close(); finish(GLOBAL); return true; }
        if (!q.names || !q.names.length) { close(); finish(""); return true; }
        return false;
      }
    });
  });

  // The global Object filter field.
  var gInput = document.getElementById("object-filter"), gBtn = document.getElementById("of-global-edit");
  if (gInput && gBtn) {
    gBtn.addEventListener("click", function () {
      if (!catalog) return;
      var union = [], seen = {};
      (catalog.models || []).forEach(function (m) { (m.classes || []).forEach(function (c) { if (!seen[c]) { seen[c] = true; union.push(c); } }); });
      var current = CU.parseList(gInput.value);
      var set = function (v) { gInput.value = v; gInput.dispatchEvent(new Event("input", { bubbles: true })); gInput.dispatchEvent(new Event("change", { bubbles: true })); };
      open({
        title: "Object filter (all models)",
        entries: entriesFor(union.concat(current)), selected: current, own: union,
        quickSets: [{ label: "All (no filter)", names: [] }].concat(CU.quickSetsFor({
          classes: union, hidden: [], entries: (catalog.entries || []), models: []
        }).filter(function (q) { return q.label !== "All classes"; })),
        onApply: function (sel) { set(sel.join(", ")); },
        onQuick: function (q) { if (!q.names || !q.names.length) { close(); set(""); return true; } return false; }
      });
    });
  }

  CP.fetchCatalog().then(function (c) {
    catalog = c;
    summarizeAll();
    if (gBtn) gBtn.hidden = false;
  }).catch(function () {});
  // The Models card is re-rendered when models are added or removed.
  if (window.MutationObserver) new MutationObserver(function () { if (catalog) summarizeAll(); }).observe(card, { childList: true });
})();
// Storage card (Resources tab): sizes from /v1/storage ("safe to clear" with Clear, "your data"
// with Remove for exports only); asked again while the server is still measuring. Your data's
// total leaves out the rows rebuilt or downloaded again when needed (`rebuilt`, the toolchains and
// runtimes not loaded), named apart beside it (`rebuilt_bytes`). Rows sort by size, largest first.
(function () {
  var body = document.getElementById("storage-body"), msg = document.getElementById("storage-msg"), free = document.getElementById("storage-free");
  if (!body || !window.fetch) return;
  var el = PrismDom.el, fmt = PrismFmt.bytes;
  function table(title, items, total, rebuilt) {
    var wrap = el("div");
    var h = el("h3", null, title + " ");
    h.appendChild(el("span", "muted small", fmt(total - (rebuilt || 0))));
    if (rebuilt) h.appendChild(el("span", "muted small", " \u00b7 plus " + fmt(rebuilt) + " rebuilt or downloaded again when needed"));
    wrap.appendChild(h);
    if (!items.length) { wrap.appendChild(el("p", "muted", "Nothing here.")); return wrap; }
    var scroll = el("div", "scroll"), t = el("table", "storage rcards");
    var head = el("thead"), hr = el("tr");
    ["Item", "Size", "Action"].forEach(function (c) { var th = el("th", c === "Size" ? "num" : null, c); if (c === "Action") th.setAttribute("data-sort-off", ""); if (c === "Size") th.setAttribute("data-sort-col", "size"); hr.appendChild(th); });
    head.appendChild(hr); t.appendChild(head);
    var tb = el("tbody");
    items.forEach(function (i) {
      var tr = el("tr"); tr.dataset.id = i.id;
      var name = el("td", "rc-title-plain", i.title);
      name.appendChild(el("br"));
      name.appendChild(el("code", "small", i.path));
      if (i.rebuilt) { name.appendChild(document.createTextNode(" ")); name.appendChild(el("span", "chip", "rebuilt when needed")); }
      if (i.note) { name.appendChild(el("br")); name.appendChild(el("span", "muted", i.note)); }
      // What the row holds (compiled models of a cache, a tools row's folders, run folders no
      // record names): listed under it, already counted in its size.
      if (i.parts && i.parts.length) {
        var ul = el("ul", "storage-parts small");
        i.parts.forEach(function (p) {
          var li = el("li");
          li.appendChild(el("span", null, p.title + " "));
          li.appendChild(el("span", "muted", p.size));
          li.appendChild(el("br"));
          li.appendChild(el("code", "small", p.path));
          if (p.note) { li.appendChild(el("br")); li.appendChild(el("span", "muted", p.note)); }
          ul.appendChild(li);
        });
        name.appendChild(ul);
      }
      tr.appendChild(name);
      // Sorted by the bytes behind the shown text ("9.9 MB" and "10 MB" alone would not order).
      var size = el("td", "num", i.size); size.dataset.label = "Size";
      if (typeof i.bytes === "number") size.setAttribute("data-v", String(i.bytes));
      tr.appendChild(size);
      var act = el("td", "rc-action");
      if (i.action === "clear" || i.action === "remove") {
        var b = el("button", "small " + (i.action === "remove" ? "danger" : "secondary"), i.action === "remove" ? "Remove" : "Clear");
        b.type = "button";
        b.addEventListener("click", function () { run(i, b); });
        act.appendChild(b);
      }
      tr.appendChild(act);
      tb.appendChild(tr);
    });
    t.appendChild(tb); scroll.appendChild(t); wrap.appendChild(scroll);
    // Sortable (sort.js); every re-render (a poll while measuring) builds it again with the sort
    // the user chose.
    PrismSort.attach(t, {key: title === "Safe to clear" ? "storage-safe" : "storage-data", defaultKeys: [{col: "size", dir: "desc"}]});
    return wrap;
  }
  function render(j) {
    var r = j.report;
    if (!r) { body.replaceChildren(el("p", "muted", "Measuring\u2026")); return; }
    var parts = [table("Safe to clear", r.safe, r.safe_bytes), table("Your data", r.data, r.data_bytes, r.rebuilt_bytes)];
    if (j.computing) parts.unshift(el("p", "muted small", "Measuring again\u2026"));
    body.replaceChildren.apply(body, parts);
    if (free) free.textContent = r.free_bytes === null || r.free_bytes === undefined ? "" : fmt(r.free_bytes) + " free";
  }
  // Asked again every 2 s while the server is still measuring (PrismPoll: one request at a time,
  // none while the tab is hidden).
  var poller = PrismPoll.create({period: 2000, more: function (computing) { return computing; }, run: function () {
    return PrismFetch.send("/v1/storage", {cache: "no-store"}).then(function (a) {
      var j = a.body;
      render(j);
      return !!j.computing;
    }).catch(function () { body.replaceChildren(el("p", "muted", "Could not measure the storage; reload the page.")); return false; });
  }});
  function load() { poller.kick(); }
  function run(i, b) {
    var remove = i.action === "remove";
    var q = remove ? "Remove " + i.title + " (" + i.size + ")? It cannot be undone." : "Clear " + i.title + " (" + i.size + ")?";
    if (!confirm(q)) return;
    b.disabled = true;
    msg.textContent = remove ? "Removing\u2026" : "Clearing\u2026";
    var form = new URLSearchParams();
    if (remove) form.set("name", i.id.replace(/^export:/, "")); else form.set("id", i.id);
    PrismFetch.send(remove ? "/v1/storage/exports/remove" : "/v1/storage/clear", {method: "POST", body: form})
      .then(function (a) { var j = a.body; msg.textContent = j.message || (j.success ? "done" : "failed"); load(); })
      .catch(function () { msg.textContent = "The request failed; reload the page."; b.disabled = false; });
  }
  load();
})();
