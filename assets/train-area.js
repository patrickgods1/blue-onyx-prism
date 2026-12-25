// Train area, every tab: the status strip at the top (counts per tab and the one suggested next
// action, GET /v1/train/summary, filled after the page is up so a large dataset never holds it back;
// the same answer fills the rail's badges, PrismShell.show, so a Train tab runs no second summary
// poll), the Jobs tab's list of every job still working (GET /v1/train/jobs, every 3 s on that tab:
// step, percent, time left, a link to where it lives): the training queue's jobs, and beside it the
// Dataset tab's exports and X-AnyLabeling imports, a benchmark run and model exports; and the URL.
// A form's answer is the tab itself, rendered at the form's POST address: the address
// bar goes to the tab's own URL, so a reload shows it again instead of asking to resubmit. A
// #fragment inside a closed section opens it.
//
// TrainArea (first part, nothing done at load, so node loads it; tests/it/js_training.rs): what the
// tab scripts share. The Import, Auto-label, Train, Models and Jobs tabs each have their own script
// (train-import.js, train-autolabel.js, train-train.js, train-models.js, train-jobs.js), loaded at
// the end of the page; they call:
// - asJson(a): the JSON body of a PrismFetch.send answer (an error answer keeps the server's own
//   words); a body that is not JSON (a proxy's HTML 502) rejects with "HTTP <status>" instead of
//   the parser's message. checked(form, name): the value of a checked radio. toggle(form, name, attr): shows
//   the `[attr]` blocks whose list names the checked radio's value (hidden ones disabled).
// - restoreForm(id): the Import, Auto-label and Train forms keep what was typed across the page
//   the server answers with (sessionStorage, once); returns the restored picked classes or null.
//   openInvalid(): an invalid field inside a closed <details> opens it, so its message shows.
// - alEntries(cat), alSelection(picker, catalog, CP): the auto-label class picker's entries and
//   what it holds (Import and Auto-label tabs). keepAlOptions(form) / alOptions(): the settings
//   of the last auto-label run (localStorage, else the form's defaults), for the run an import
//   chains.
// - jobs(query): GET /v1/train/jobs (with `query`, e.g. "tasks=busy"; asked inside a poll run,
//   it carries the poll mark: the request goes out synchronously): resolves {active, queued, all (active then queued), task, tasks};
//   rejects on an answer that is not ok, not JSON or holds no job list, so a PrismPoll chain built
//   on it backs off. The Jobs tab's list, the Dataset tab's export lines, the Refine tab's check
//   and the Review tab's followed task follow it.
// - nextShown(next, tab, here): whether the strip's "Suggested next" line shows on `tab` (`here`:
//   the page's query and fragment), see below.
// - latest(delay): "latest request wins" (PrismPoll.latest: begin, stop, busy) plus `later(fn)`,
//   which runs `fn` once `delay` ms after the last call (a field's typing settles first): the
//   Import, Auto-label and Train tabs' previews.
// - follow(): the Jobs tab's history (#training-history; the Models list shares parts): Remove
//   asks first, each run's Log box keeps its open state, the run metrics (train-metrics.js; a run's
//   charts inside a closed <details class="tr-charts"> are drawn when it first opens) and settings
//   lines, the early-stop notice's Continue, and live progress of the queued and running runs and
//   jobs: GET /v1/train?poll=1 every 3 s while one is busy and the tab shows (a PrismPoll chain),
//   then the page goes to its own address (here(): with the Jobs tab's filter) once one
//   finishes, so the results show. ride(fn): the Jobs tab's live list runs inside that chain's
//   tick while it runs, so the tab has one 3 s chain, never two. On Import,
//   Auto-label and Train the "Last <kind>" line (`.tr-last[data-job]`) names a busy job: the
//   cheap job list (jobs()) is asked every 3 s, and the page goes to its own address once that job
//   has left it.
(function (root) {
  "use strict";

  function asJson(a) {
    if (!a.body) throw new Error("HTTP " + a.status);
    return a.body;
  }

  // The value of the checked radio `name` of `form`.
  function checked(form, name) {
    var r = form.querySelector('input[name="' + name + '"]:checked');
    return r ? r.value : "";
  }

  // Show the `[attr]` blocks of `form` whose space-separated list names `value`. A hidden
  // block's fields are disabled (not posted, not validated: a stale value there must not block
  // the form); the server ignores the fields the choice does not use anyway.
  function toggle(form, name, attr) {
    if (!form) return;
    var update = function () {
      var v = checked(form, name);
      form.querySelectorAll("[" + attr + "]").forEach(function (el) {
        var off = el.getAttribute(attr).split(" ").indexOf(v) < 0;
        el.hidden = off;
        el.querySelectorAll("input, select, textarea").forEach(function (f) { f.disabled = off; });
      });
    };
    form.querySelectorAll('input[name="' + name + '"]').forEach(function (r) {
      r.addEventListener("change", update);
    });
    update();
  }

  // The form `id` keeps what was typed across the page the server answers with (it renders the
  // defaults, also after "Not queued: ..."): a submission that goes ahead stashes the visible
  // fields in sessionStorage (`formdata`, after the submit handlers added the picked classes),
  // the next load puts them back once, before the tab script's toggles read them. Only fields
  // that existed at submit are touched (a folder saved meanwhile keeps its default); hidden
  // inputs are not restored. Returns the picked classes the submission posted, or null.
  function restoreForm(id) {
    var form = document.getElementById(id);
    if (!form) return null;
    var KEY = "bop.training.form." + id;
    var keyOf = function (el, seen) {
      if (el.type === "checkbox" || el.type === "radio") return el.name + "\u0000" + el.value;
      var n = seen[el.name] = (seen[el.name] || 0) + 1;
      return el.name + "\u0000#" + n;
    };
    var kept = function (el) {
      return el.name && el.type !== "hidden" && el.type !== "file" && el.type !== "submit" && el.type !== "button";
    };
    form.addEventListener("formdata", function () {
      var v = {}, seen = {}, classes = [];
      Array.prototype.forEach.call(form.elements, function (el) {
        if (el.type === "hidden" && el.name === "classes") classes.push(el.value);
        if (!kept(el)) return;
        var k = keyOf(el, seen);
        if (el.type === "checkbox" || el.type === "radio") v[k] = el.checked;
        else if (el.multiple) v[k] = Array.prototype.filter.call(el.options, function (o) { return o.selected; }).map(function (o) { return o.value; });
        else v[k] = el.value;
      });
      try { window.sessionStorage.setItem(KEY, JSON.stringify({ fields: v, classes: classes })); } catch (e) { /* storage blocked */ }
    });
    var saved = null;
    try {
      saved = JSON.parse(window.sessionStorage.getItem(KEY) || "null");
      window.sessionStorage.removeItem(KEY);
    } catch (e) { saved = null; }
    if (!saved || typeof saved.fields !== "object") return null;
    var seen = {};
    Array.prototype.forEach.call(form.elements, function (el) {
      if (!kept(el)) return;
      var k = keyOf(el, seen);
      if (!Object.prototype.hasOwnProperty.call(saved.fields, k)) return;
      var x = saved.fields[k];
      if (el.type === "checkbox" || el.type === "radio") el.checked = !!x;
      else if (el.multiple && Array.isArray(x)) Array.prototype.forEach.call(el.options, function (o) { o.selected = x.indexOf(o.value) >= 0; });
      else if (typeof x === "string") el.value = x;
    });
    return Array.isArray(saved.classes) && saved.classes.length ? saved.classes : null;
  }

  // An invalid field inside a closed <details> (Sampling options, Advanced) cannot show its
  // message: open it first.
  function openInvalid() {
    document.querySelectorAll("form").forEach(function (f) {
      f.addEventListener("invalid", function (ev) {
        var d = ev.target.closest && ev.target.closest("details");
        if (d && !d.open) d.open = true;
      }, true);
    });
  }

  // The class picker's entries of catalog `cat`.
  function alEntries(cat) {
    var out = root.ClassPicker.util.mergeEntries(cat.entries || [], (cat.classes || []));
    out.forEach(function (e) { if ((cat.classes || []).indexOf(e.name) >= 0) e.in_list = true; e.hidden = root.ClassPicker.util.isHidden(e.name, cat.hidden); });
    return out;
  }
  // What the picker `picker` holds, for the Preview and the auto-label an import chains.
  function alSelection(picker, catalog, CP) {
    var names = picker.getSelected();
    return {
      names: names,
      missing: CP.util.missingFrom(names, catalog.classes || []).length > 0,
      listed: function () { return names.filter(function (n) { return (catalog.classes || []).indexOf(n) >= 0; }); },
      ensure: function () { return CP.ensureInList(names, catalog); }
    };
  }

  // The settings of an auto-label run, kept for the run an import chains on the Import tab: the
  // form's fields without the frames, classes and confirmations, which are that form's own.
  var AL_OPTIONS = "bop.training.alOptions";
  var AL_DEFAULTS = [
    ["mode", "labelers"], ["gdino", "tiny"], ["vlm", "2b"], ["vlm_batch", "on"], ["vlm_min_on", "on"],
    ["vlm_min_score", "0.15"], ["rfdetr", "on"], ["siglip", "on"], ["prefetch", "on"],
    ["run_options", "1"], ["keep_on_cancel", "on"]
  ];
  var AL_NOT_OPTIONS = ["classes", "confirm_large", "status", "scene", "camera", "label", "auto", "limit", "frames", "again", "missing_only"];
  function keepAlOptions(form) {
    form.addEventListener("formdata", function (ev) {
      var kept = [];
      ev.formData.forEach(function (value, name) {
        if (typeof value === "string" && AL_NOT_OPTIONS.indexOf(name) < 0) kept.push([name, value]);
      });
      try { window.localStorage.setItem(AL_OPTIONS, JSON.stringify(kept)); } catch (e) { /* defaults next time */ }
    });
  }
  function alOptions() {
    var kept = null;
    try { kept = JSON.parse(window.localStorage.getItem(AL_OPTIONS) || "null"); } catch (e) { kept = null; }
    return Array.isArray(kept) && kept.length ? kept : AL_DEFAULTS;
  }

  function jobs(query) {
    return PrismFetch.send("/v1/train/jobs" + (query ? "?" + query : ""), { cache: "no-store" })
      .then(function (a) {
        if (!a.ok) throw new Error("HTTP " + a.status);
        if (a.body == null) throw new Error("not JSON");
        return a.body;
      })
      .then(function (j) {
        if (!j || !j.jobs || !Array.isArray(j.jobs.active) || !Array.isArray(j.jobs.queued)) throw new Error("no job list in the answer");
        return { active: j.jobs.active, queued: j.jobs.queued, all: j.jobs.active.concat(j.jobs.queued), task: j.task, tasks: j.tasks };
      });
  }

  function follow() {
    // Removing a job from the list, or a run's files, asks first (the form's data-confirm).
    document.querySelectorAll("form[data-confirm]").forEach(function (f) {
      f.addEventListener("submit", function (e) {
        if (!window.confirm(f.dataset.confirm)) e.preventDefault();
      });
    });

    // Live progress: runs (`data-run`) and the other jobs (`data-task`) share the one table.
    var table = document.getElementById("training-history");
    var busy = {};
    var isBusy = function (s) { return s === "queued" || s === "running" || s === "paused"; };
    ["run", "task"].forEach(function (attr) {
      if (!table) return;
      table.querySelectorAll("tr[data-" + attr + "]").forEach(function (tr) {
        var st = tr.querySelector('[data-field="state"]');
        if (st && isBusy(st.textContent)) busy[tr.dataset[attr]] = true;
      });
    });
    lastLine();

    // Metrics (curves, per-epoch table, columns) of the runs that report a history: rendered on
    // load for every run (finished ones too) and again when the history, batch or columns change.
    var metricsState = { columns: [], metrics: [], data: null };
    function logBoxes() {
      // The Log <details> keeps its open state per run for this tab.
      document.querySelectorAll("details.tr-logbox").forEach(function (d) {
        var key = "prism.training.log." + d.dataset.run;
        try { if (window.sessionStorage.getItem(key) === "1") d.open = true; } catch (e) { /* storage blocked */ }
        d.addEventListener("toggle", function () {
          try { window.sessionStorage.setItem(key, d.open ? "1" : "0"); } catch (e) { /* storage blocked */ }
        });
      });
    }
    logBoxes();
    function availableKeys(data) {
      var seen = {}, raw = [];
      (data.runs || []).forEach(function (r) {
        var h = r.progress && r.progress.history;
        if (h) window.TrainMetrics.keysOf(h).forEach(function (k) { if (!seen[k]) { seen[k] = true; raw.push(k); } });
      });
      var known = (data.metrics || metricsState.metrics || []).map(function (m) { return m.id; }).filter(function (id) { return seen[id]; });
      return known.concat(raw.filter(function (k) { return known.indexOf(k) < 0; }).sort());
    }
    function saveColumns(list) {
      return PrismFetch.send("/v1/train/metric-columns", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ columns: list })
      }).then(function (res) {
        var j = res.body;
        if (!res.ok || !j || j.success === false) {
          return { ok: false, message: (j && j.message) || "The server answered HTTP " + res.status + " (the columns were not saved)." };
        }
        metricsState.columns = j.columns || list;
        // renderMetrics takes the columns from the last poll's answer: keep it current.
        if (metricsState.data) metricsState.data.metric_columns = metricsState.columns;
        renderMetrics(metricsState.data, true);
        return { ok: true };
      });
    }
    // A run's charts inside a closed <details class="tr-charts"> wait until it opens (a long
    // history draws nothing nobody looks at); the rest draw at once.
    function shown(host) {
      var d = host.closest("details.tr-charts");
      return !d || d.open;
    }
    function renderMetrics(data, force) {
      if (!data || !window.TrainMetrics) return;
      metricsState.data = data;
      if (data.metric_columns) metricsState.columns = data.metric_columns;
      if (data.metrics) metricsState.metrics = data.metrics;
      var avail = availableKeys(data);
      var byId = {};
      (data.runs || []).forEach(function (r) { byId[r.id] = r; });
      document.querySelectorAll(".tr-metrics[data-run]").forEach(function (host) {
        if (!shown(host)) return;
        var r = byId[host.dataset.run];
        var sig = r ? window.TrainMetrics.signature(r.progress, metricsState.columns) + "|" + r.state + "|" + avail.length : "";
        var row = host.closest("tr");
        // Same history and columns: only the tiles move (batch, learning rate, time left).
        if (!force && host.dataset.sig === sig) {
          if (r && r.progress && window.TrainMetrics.refresh) {
            window.TrainMetrics.refresh(host, r.progress, metricsState.metrics, { running: r.state === "running" });
          }
          return;
        }
        host.dataset.sig = sig;
        if (r && r.progress) {
          window.TrainMetrics.render(host, r.progress, metricsState.columns, metricsState.metrics, {
            runId: r.id, available: avail, running: r.state === "running", onColumns: saveColumns
          });
        } else {
          host.replaceChildren();
        }
        // A row of charts shows once it holds some; one the server showed (the run has a
        // history) stays while it is open, so the <details> never vanishes under the pointer.
        if (row && row.classList.contains("tr-metrics-row")) {
          var empty = host.childNodes.length === 0;
          if (!host.closest("details.tr-charts")) row.hidden = empty; else if (!empty) row.hidden = false;
        }
      });
    }
    // The run's settings under its progress text, joined with " · ": device, batch (and the OOM
    // retry that lowered it), input size, learning rate and schedule, epoch cap, patience, the
    // metric selected by (when not mAP), seed, scene, data loader workers. From progress.settings
    // (what the job resolved) and the trainer's
    // start event (batch_size, imgsz); a run queued before those existed falls back to its
    // request's recipe. Missing parts are left out; nothing known = no line.
    function lrText(v) { return v === 0 ? "0" : (+v.toPrecision(4)).toExponential(); }
    var isNum = function (v) { return typeof v === "number" && !isNaN(v); };
    function metricShort(id) {
      var m = (metricsState.metrics || []).filter(function (x) { return x.id === id; })[0];
      return (m && m.short) || id;
    }
    function settingsParts(r) {
      var p = r.progress || {}, s = p.settings || null, rec = (r.request && r.request.recipe) || {};
      var out = [];
      var dev = r.device || p.device || (s && s.gpu) || "";
      if (dev) out.push(dev);
      var want = s && isNum(s.batch) ? s.batch : rec.batch;
      if (isNum(p.batch_size)) out.push("batch " + p.batch_size + (isNum(want) && p.batch_size < want ? " (OOM retry from " + want + ")" : ""));
      else if (isNum(want)) out.push("batch " + want);
      var px = isNum(p.imgsz) ? p.imgsz : rec.imgsz;
      if (isNum(px)) out.push(px + " px");
      if (s) {
        var lr = isNum(s.lr) ? "lr " + lrText(s.lr) : "lr auto";
        if (s.lr_schedule) lr += " " + s.lr_schedule + (isNum(s.lr_min_factor) ? " → " + (+s.lr_min_factor.toPrecision(3)) + "×" : "");
        if (isNum(s.lr_encoder)) lr += ", enc " + lrText(s.lr_encoder);
        out.push(lr);
      } else if (isNum(rec.lr)) {
        out.push("lr " + lrText(rec.lr));
      }
      var cap = s && isNum(s.epochs) ? s.epochs : isNum(rec.epochs) ? rec.epochs : p.epochs;
      if (isNum(cap) && cap > 0) out.push("cap " + cap + " ep");
      var pat = s && isNum(s.patience) ? s.patience : p.patience;
      if (isNum(pat)) out.push(pat > 0 ? "patience " + pat + (s && s.patience_doubled ? " (×2, small val)" : "") : "early stop off");
      var select = s ? s.select_metric : rec.select_metric;
      // "selected by F2 over car, person": the classes with enough validation boxes (the support
      // event, TrainMetrics.selectedBy); an older record names the metric only.
      var TM = window.TrainMetrics;
      var by = !p.select_fallback && TM && TM.selectedBy ? TM.selectedBy(p, function (id) { return { short: metricShort(id) }; }) : "";
      if (p.select_fallback) out.push("selected by mAP (" + metricShort(p.select_fallback.metric) + " failed at epoch " + p.select_fallback.epoch + ")");
      else if (by) out.push("selected " + by);
      else if (select && select !== "map") out.push("selected by " + metricShort(select));
      var seed = s && isNum(s.seed) ? s.seed : r.request && isNum(r.request.train_seed) ? r.request.train_seed : null;
      if (seed !== null) out.push("seed " + seed);
      if (s && typeof s.scene === "string" && s.scene && s.scene !== "all") out.push(s.scene);
      // training.ignore: said only when it is not the default (records before it are drop-frame).
      if (s && s.ignore === "drop-frame") out.push("frames with a too-small object left out");
      if (s && isNum(s.workers)) out.push("workers " + s.workers);
      return out;
    }
    function settingsLine(tr, r) {
      // After the busy row's progress; in a finished row inside its More (jobs.html `outcome`,
      // a details.tr-done), after the facts line: its closed line stays one line.
      var desc = tr.querySelector('[data-field="describe"]');
      if (!desc) {
        var done = tr.querySelector('[data-field="outcome"]');
        desc = done && (done.querySelector(".tr-done-facts") || done.querySelector("summary"));
      }
      if (!desc) return;
      var line = tr.querySelector(".tr-settings");
      var text = settingsParts(r).join(" · ");
      if (!line) {
        if (!text) return;
        line = document.createElement("p");
        line.className = "muted small tr-settings";
        desc.parentNode.insertBefore(line, desc.nextSibling);
      }
      line.textContent = text;
      line.hidden = !text;
    }
    function renderSettings(data) {
      var t = table;
      if (!t || !data) return;
      (data.runs || []).forEach(function (r) {
        var tr = t.querySelector('tr[data-run="' + r.id + '"]');
        if (tr) settingsLine(tr, r);
      });
    }
    // The light answer of GET /v1/train?poll=1 (src/server/train/runs/poll.rs): the epochs this
    // page holds are named in `have` and not sent again; TrainMetrics.poll puts the whole history
    // back on each run, so the answer reads as a full one. No capability (the Auto-label tab's GPU
    // fit check fetches it once), no losses, logs only of busy jobs, no metrics catalog after the
    // first (renderMetrics keeps it). Without train-metrics.js (no run on the page) nothing is
    // held and every history comes whole.
    var pollStore = {};
    function fetchTraining() {
      var P = window.TrainMetrics && window.TrainMetrics.poll;
      var have = P ? P.have(pollStore) : "";
      // Any `have` (an empty one too) also says the page holds the metrics catalog: not sent again.
      var holds = have || (metricsState.metrics && metricsState.metrics.length);
      return PrismFetch.send("/v1/train?poll=1" + (holds ? "&have=" + have : ""), { cache: "no-store" })
        .then(function (res) {
          if (!res.ok) throw new Error("HTTP " + res.status);
          return res.body;
        })
        .then(function (data) {
          if (P) P.merge(pollStore, data.runs);
          return data;
        });
    }
    function loadMetrics() {
      var hosts = Array.prototype.slice.call(document.querySelectorAll(".tr-metrics[data-run]"));
      if (!hosts.filter(shown).length) return;
      fetchTraining()
        .then(function (data) { renderSettings(data); renderMetrics(data, false); })
        .catch(function () {});
    }
    // Opening a run's charts draws them: from the last answer, else one is asked for.
    document.querySelectorAll("details.tr-charts").forEach(function (d) {
      d.addEventListener("toggle", function () {
        if (!d.open) return;
        if (metricsState.data) renderMetrics(metricsState.data, false); else loadMetrics();
      });
    });

    // Continue hides the notice of that early-stop point (the run goes on by itself; a later
    // point shows again).
    function extendKey(el) { return "bop-extend:" + el.dataset.run + ":" + el.dataset.ext; }
    function extendDismissed(el) {
      try { return sessionStorage.getItem(extendKey(el)) === "1"; } catch (e) { return false; }
    }
    document.querySelectorAll('[data-field="extend"]').forEach(function (el) {
      if (extendDismissed(el)) el.hidden = true;
      var btn = el.querySelector('[data-action="extend-continue"]');
      if (btn) btn.addEventListener("click", function () {
        try { sessionStorage.setItem(extendKey(el), "1"); } catch (e) { /* private mode: hide only */ }
        el.hidden = true;
      });
    });

    if (Object.keys(busy).length === 0) { loadMetrics(); return; }
    function describe(r, list) {
      if (r.state === "queued") {
        if (!r.after) return "queued";
        var dep = (list || []).filter(function (x) { return x.id === r.after; })[0];
        return "queued (after " + (dep && dep.kind === "import" ? "import " : "") + r.after + ")";
      }
      if (r.state !== "running" && r.state !== "paused") return r.state;
      var s = r.stage ? String(r.stage).replace(/_/g, " ") : "starting";
      if (r.state === "paused") return r.stage ? "paused (" + s + " " + r.step + "/" + r.steps + ")" + (r.detail ? ": " + r.detail : "") : "paused";
      return s + " (" + r.step + "/" + r.steps + ")" + (r.detail ? ": " + r.detail : "");
    }
    function update(table, attr, list) {
      var finished = false;
      if (!table) return false;
      (list || []).forEach(function (r) {
        var tr = table.querySelector("tr[data-" + attr + '="' + r.id + '"]');
        if (!tr) return;
        var set = function (f, v) {
          var el = tr.querySelector('[data-field="' + f + '"]');
          if (!el) return;
          if (f === "percent") el.value = v; else el.textContent = v;
        };
        set("state", r.state);
        set("percent", r.percent);
        set("describe", describe(r, list));
        // The actual batch / input size arrive with the trainer's start event: kept current.
        if (attr === "run") settingsLine(tr, r);
        // A queued run's charts row is hidden (nothing to draw): shown, open, once it runs.
        var chartsRow = attr === "run" ? tr.nextElementSibling : null;
        if (chartsRow && chartsRow.classList.contains("tr-metrics-row") && chartsRow.hidden &&
            (r.state === "running" || r.state === "paused")) {
          chartsRow.hidden = false;
          var charts = chartsRow.querySelector("details.tr-charts");
          if (charts) charts.open = true;
        }
        // The dataset's warnings arrive once the dataset is assembled.
        var warnList = attr === "run" ? tr.querySelector('[data-field="warnings"]') : null;
        if (warnList) {
          var ws = (r.dataset && r.dataset.warnings) || [];
          if (warnList.childElementCount !== ws.length) {
            warnList.replaceChildren();
            ws.forEach(function (w) {
              var li = document.createElement("li");
              li.textContent = w;
              warnList.appendChild(li);
            });
          }
          warnList.hidden = !ws.length;
        }
        if (r.log && r.log.length) {
          var logEl = tr.querySelector('[data-field="log"]');
          var box = logEl && logEl.closest("details.tr-logbox");
          if (box) { box.hidden = false; set("log", r.log.slice(-40).join("\n")); }
          else set("log", r.log.slice(-6).join("\n"));
        }
        // Pause while running, Resume while paused (Cancel in both).
        var pause = tr.querySelector('[data-field="pause"]');
        var resume = tr.querySelector('[data-field="resume"]');
        if (pause) pause.hidden = r.state !== "running";
        if (resume) resume.hidden = r.state !== "paused";
        // Finish now: a run in its training stage that has not stopped or started exporting.
        var finish = tr.querySelector('[data-field="finish"]');
        if (finish) {
          var p = r.progress || {};
          finish.hidden = !((r.state === "running" || r.state === "paused") && r.stage === "train" && !p.stopped && !p.phase && !r.retrying);
        }
        // An early-stop point passed while validation still improves: Stop now / Continue.
        var ext = tr.querySelector('[data-field="extend"]');
        if (ext) {
          var n = (r.progress || {}).extension;
          var show = !!n && finish && !finish.hidden;
          if (show) {
            ext.dataset.ext = String(n.extension);
            set("extend-text", n.text);
            set("extend-stop", "Stop now and keep epoch " + n.keep_epoch);
          }
          ext.hidden = !show || extendDismissed(ext);
        }
        if (busy[r.id] && !isBusy(r.state)) finished = true;
      });
      return finished;
    }
    // One tick: false once a job this page showed busy has finished and the page moves on (the
    // loop stops). A chained loop, never an interval: the next request leaves 3 s after this one
    // answered, none while the tab is hidden, and one at once when it shows again, so a run that
    // finished meanwhile still navigates.
    function tick() {
      // The Jobs tab's live list rides this tick (ride()): one 3 s chain on the page.
      var also = riders.map(function (fn) { return fn(); });
      return Promise.all([fetchTraining()].concat(also)).then(function (out) {
        var data = out[0];
        var a = update(table, "run", data.runs);
        var b = update(table, "task", data.tasks);
        renderMetrics(data, false);
        // States and progress changed in place: the user's sort (sort.js) again.
        if (table) PrismSort.apply(table);
        if (!(a || b)) return true;
        // Not reload(): the page may be the answer to a POST, and reloading it would ask to
        // resubmit (and queue the job again). The poll navigates, not the user: no activity.
        PrismPoll.navigate(here(window.location));
        return false;
      });
    }
    followPoll = PrismPoll.create({ run: tick, period: 3000, more: function (go) { return go !== false; } });
    followPoll.start();
  }

  // Another reader of follow()'s 3 s tick (the Jobs tab's live list, below): while follow() runs
  // its chain, `fn` (a promise; its rejection backs the chain off) runs in each of its ticks, so
  // the tab polls once, never twice. Returns that chain (kick, state), or null when follow() runs
  // none (nothing busy in the history): the reader then polls on its own.
  var riders = [], followPoll = null;
  function ride(fn) {
    if (!followPoll) return null;
    riders.push(fn);
    followPoll.kick();
    return followPoll;
  }

  // The address a page goes to when a job it follows ends: its own, with the Jobs tab's filter
  // (`?kind=`, `?failed=1`) kept on a tab's address; a form's POST address never keeps a query.
  function here(loc) {
    var tab = /^\/train\/[a-z]+$/.test(loc.pathname);
    return loc.pathname + (tab ? loc.search : "") + loc.hash;
  }

  // The "Last <kind>" line of Import, Auto-label and Train while it names a busy job: once the job
  // has left the list of jobs still working, the page goes to its own address (the tab's results,
  // an import's new frames, show). The list is memory only on the server, so 3 s is cheap.
  function lastLine() {
    var line = document.querySelector(".tr-last[data-job]");
    if (!line) return;
    var id = line.dataset.job;
    PrismPoll.create({
      run: function () {
        return jobs().then(function (j) {
          if (j.all.some(function (x) { return x.id === id; })) return true;
          PrismPoll.navigate(here(window.location));
          return false;
        });
      },
      period: 3000,
      more: function (go) { return go !== false; }
    }).start();
  }

  // The "Suggested next" line, only where it leads somewhere: not on the page it links to (a
  // link that asks for a list or a card the page is not on, Review's `?auto=refine` or Refine's
  // `#quick-check`, still leads somewhere), not on Jobs for a job (the tab shows the job), not a
  // model decision (benchmark it, use it) on the data tabs, whose work it does not continue, and
  // never on Review (the frame keeps the room).
  var MODEL_STEPS = ["benchmark_model", "use_model"], DATA_TABS = ["collect", "import", "autolabel", "refine"];
  function nextShown(n, tab, here) {
    if (tab === "review" || (n.key === "job" && tab === "jobs")) return false;
    if (MODEL_STEPS.indexOf(n.key) >= 0 && DATA_TABS.indexOf(tab) >= 0) return false;
    var at = n.link.search(/[?#]/), more = at < 0 ? "" : n.link.slice(at);
    return !(n.tab === tab && (!more || more === here));
  }

  // The strip's counts: one definition per word (src/server/train/next_step.rs Summary, the glossary's
  // frames_* keys). "To review" is the Review list (frames_queued; Review's own count leaves out
  // the frames whose details file is missing or unreadable, which it lists as unreadable); the
  // unreviewed frames never sent to it show as "not sent to review" (on Collect too) so the
  // number never reads as lost work. `counted` false: the review counts show "…". Files and folders
  // the count could not read stand behind the review counts, which leave their frames out, and before
  // the exports: Review's strip is one line, cut off at its end.
  function stripItems(s) {
    var unknown = s.counted ? null : "…";
    var plural = function (n, one, many) { return n === 1 ? one : many; };
    var out = [
      { tab: "collect", n: s.frames_collected, word: "collected", term: "frames_collected" },
      { tab: "review", n: unknown || s.frames_queued, word: "to review", term: "frames_to_review",
        note: !unknown && s.boxes_queued ? "(" + s.boxes_queued + " " + plural(s.boxes_queued, "box", "boxes") + ")" : "" }
    ];
    if (!unknown && s.frames_not_sent > 0) {
      out.push({ tab: "collect", href: "/train/review?source=all", n: s.frames_not_sent, word: "not sent to review", term: "frames_not_sent" });
    }
    out.push({ tab: "dataset", n: unknown || s.frames_reviewed, word: "reviewed", term: "frames_reviewed" });
    if (!unknown && s.unreadable > 0) {
      out.push({ tab: "dataset", href: "/train/dataset#coverage", n: s.unreadable,
        word: plural(s.unreadable, "file or folder", "files or folders") + " not read" });
    }
    out.push(
      { tab: "dataset", n: s.exports, word: plural(s.exports, "export", "exports"), term: "exports" },
      { tab: "train", n: s.runs, word: plural(s.runs, "run", "runs") },
      { tab: "models", n: s.models, word: plural(s.models, "model", "models") }
    );
    return out;
  }

  // "Latest request wins" with a debounce (see the head of this file).
  function latest(delay) {
    var loads = PrismPoll.latest(), timer = null;
    return {
      begin: loads.begin, stop: loads.stop, busy: loads.busy,
      later: function (fn) {
        if (timer) clearTimeout(timer);
        timer = setTimeout(function () { timer = null; fn(); }, delay);
      }
    };
  }

  // The sticky bar's line beside a tab's main button: what pressing it does, in one sentence.
  // Pure (node-tested in tests/it/js_training.rs); each tab's script reads its form into `o`.
  // import: {source: "path"|"url"|"dataset", path, url, dataset (the picked footage's title),
  //   licensed (the licence confirmation ticked), frames, autolabel (the chained run ticked)}.
  // What the form still needs before Import can start (the page disables Import until none):
  // a file or folder, or a URL, and for both the licence confirmation (pinned footage needs none).
  function importMissing(o) {
    var out = [];
    if (o.source === "dataset") {
      if (!o.dataset) out.push("no pinned footage is listed here");
      return out;
    }
    if (o.source === "url") {
      if (!o.url) out.push("give the video's URL");
      // A video's licence must be stated (a file or folder defaults to "own footage").
      if (!o.license) out.push("state the video's licence");
    } else if (!o.path) out.push("choose a file or folder");
    if (!o.licensed) out.push("confirm the licence");
    return out;
  }
  function importLine(o) {
    var miss = importMissing(o);
    if (miss.length) {
      var t = miss.length > 1 ? miss.slice(0, -1).join(", ") + " and " + miss[miss.length - 1] : miss[0];
      return t.charAt(0).toUpperCase() + t.slice(1) + ".";
    }
    var from;
    if (o.source === "url") from = "the video at " + o.url;
    else if (o.source === "dataset") from = o.dataset || "the pinned footage";
    else from = o.path;
    var n = o.frames ? "Up to " + o.frames + " frames from " : "Frames from ";
    return n + from + (o.autolabel ? ", then auto-label them." : ".");
  }
  // How long a full check takes, scaled from the Refine card's figure (4 folds of 8 epochs:
  // about an hour on a mid-range GPU); "" when the fields are not numbers.
  function refineTime(folds, epochs) {
    if (!(folds > 0) || !(epochs > 0)) return "";
    var mins = folds * epochs * 60 / 32;
    if (mins < 45) return "under an hour";
    if (mins < 90) return "about an hour";
    return "about " + Math.round(mins / 60) + " hours";
  }
  // refine: {quick (the quick check), model (its model's name), folds, epochs, scenes, cameras}.
  function refineLine(o) {
    var where = [];
    if (o.scenes && o.scenes.length) where.push(o.scenes.join(", ") + " frames");
    if (o.cameras && o.cameras.length) where.push((o.cameras.length > 1 ? "cameras " : "camera ") + o.cameras.join(", "));
    var on = where.length ? " on " + where.join(" of ") : "";
    if (o.quick) return o.model ? "Quick check with " + o.model + on + "; trains nothing and changes no box." : "Quick check: pick a model first.";
    var f = o.folds == null ? "" : o.folds + " ";
    var e = o.epochs == null ? "" : " of " + o.epochs + (o.epochs === 1 ? " epoch" : " epochs") + " each";
    var time = refineTime(o.folds, o.epochs);
    return "Full check: trains " + f + "fold models" + e + on + "; " + (time ? time + ", " : "") + "changes no box.";
  }
  // train: the run names the form queues (one per ticked scene per model); `o` (optional):
  // {compared (several scenes: the runs are compared), balance (the ticked balancing words),
  // datasets: "none" (no dataset on the page and no other folder given: Queue training is
  // disabled) | "unticked" (none ticked, no other folder) | anything else (one is given)}.
  function trainLine(names, o) {
    o = o || {};
    if (o.datasets === "none") return "No dataset yet: export your reviewed frames first.";
    if (o.datasets === "missing") return "The listed exports are missing: export again, or give another folder.";
    if (o.datasets === "unticked") return "Tick a dataset to train on.";
    if (!names.length) return "Tick a model to train.";
    var list = names.length > 3 ? names.slice(0, 3).join(", ") + ", …" : names.join(", ");
    var bal = o.balance || [];
    return "Queues " + names.length + (names.length === 1 ? " run: " : " runs: ") + list +
      (o.compared ? " (compared on the same held-out frames)" : "") +
      (bal.length ? "; training frames balanced by " + bal.join(", ") : "") + ".";
  }
  // The question before the accepted boxes of unwanted classes on reviewed frames are rejected (POST
  // /v1/review/reject-unwanted-reviewed), one text for Review, Dataset and Auto-label. `r` =
  // {frames, boxes, drawn, classes} (`reviewed_with_unwanted`): a box drawn by hand goes at the
  // frame's next save (labels::normalize), the others stay as rejected boxes. The server's message
  // after it uses the same words (bulk_routes.rs reviewed_reject_message).
  function unwantedQuestion(r) {
    var n = r.boxes, drawn = Math.min(r.drawn || 0, n), others = n - drawn;
    var text = r.frames + (r.frames === 1 ? " reviewed frame has " : " reviewed frames have ") + n +
      (n === 1 ? " accepted box of " : " accepted boxes of ") + (r.classes || []).join(", ") +
      (n === 1 ? ". Reject it too?" : ". Reject those too?");
    if (drawn) {
      text += " " + (others ? drawn + " of these boxes " + (drawn === 1 ? "was" : "were") :
        n === 1 ? "This box was" : "These boxes were") + " drawn by hand. " +
        (drawn === 1 ? "It is" : "They are") + " removed when the frame is next saved and cannot be brought back.";
      if (others) text += others === 1 ? " The other one is kept as rejected." : " The others are kept as rejected.";
    } else {
      text += n === 1 ? " It is kept as rejected." : " They are kept as rejected.";
    }
    return text + (r.frames === 1 ? " The frame stays" : " The frames stay") + " reviewed; Cancel keeps the " +
      (n === 1 ? "box as a training label." : "boxes as training labels.");
  }
  // Collect's "Send to review" note: what pressing it does with the `n` ticked frames.
  function ticksLine(n) {
    if (!n) return "Tick frames to add them to the Review list.";
    return "Adds " + n + (n === 1 ? " ticked frame" : " ticked frames") + " to the Review list.";
  }

  root.TrainArea = {
    asJson: asJson, checked: checked, toggle: toggle, restoreForm: restoreForm, openInvalid: openInvalid,
    alEntries: alEntries, alSelection: alSelection, keepAlOptions: keepAlOptions, alOptions: alOptions,
    jobs: jobs, latest: latest, follow: follow, nextShown: nextShown, stripItems: stripItems,
    importLine: importLine, importMissing: importMissing, refineLine: refineLine, trainLine: trainLine,
    ticksLine: ticksLine, unwantedQuestion: unwantedQuestion, ride: ride, here: here
  };
})(typeof globalThis !== "undefined" ? globalThis : window);

(function () {
  "use strict";
  if (typeof document === "undefined") return; // loaded by a node test: only TrainArea
  var strip = document.getElementById("train-strip");
  if (!strip) return;
  var tab = strip.dataset.tab;
  var home = "/train/" + tab;

  if (location.pathname !== home) {
    try { history.replaceState(null, "", home + location.hash); } catch (e) { /* stays */ }
  }

  function openTarget() {
    var id = location.hash.slice(1);
    var el = id && document.getElementById(id);
    if (!el) return;
    var opened = false;
    for (var d = el.closest("details"); d; d = d.parentElement && d.parentElement.closest("details")) {
      if (!d.open) { d.open = true; opened = true; }
    }
    if (opened) el.scrollIntoView();
  }
  document.addEventListener("DOMContentLoaded", openTarget);
  window.addEventListener("hashchange", openTarget);

  // A form whose button acts on ticked boxes (`data-ticks="<name>"`: Collect's Send to review):
  // the button waits for a tick and the note counts them (ticksLine). The server refuses an empty
  // one too.
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll("form[data-ticks]").forEach(function (f) {
      var btn = f.querySelector('button[type="submit"]'), note = f.querySelector("[data-ticks-note]");
      var sync = function () {
        var n = f.querySelectorAll('input[name="' + f.dataset.ticks + '"]:checked').length;
        if (btn) btn.disabled = !n;
        if (note) note.textContent = window.TrainArea.ticksLine(n);
      };
      f.addEventListener("change", sync);
      sync();
    });
  });

  var list = document.getElementById("train-counts");
  var nextText = document.getElementById("train-next-text");
  var nextLink = document.getElementById("train-next-link");
  var nextLine = nextText.closest(".train-next");
  // This script runs above the tab's content: the Jobs tab's live list is looked up once it exists.
  var jobsBox = null, jobsEmpty = null;

  // A count: the number links to its tab, the word's "?" opens its definition (PrismTip).
  function item(it) {
    var li = document.createElement("li");
    var a = document.createElement("a");
    a.href = it.href || "/train/" + it.tab;
    var b = document.createElement("strong");
    b.textContent = it.n;
    a.appendChild(b);
    a.appendChild(document.createTextNode(" " + it.word));
    if (it.note) {
      var s = document.createElement("span");
      s.className = "muted";
      s.textContent = " " + it.note;
      a.appendChild(s);
    }
    li.appendChild(a);
    if (it.term) {
      var q = document.createElement("button");
      q.type = "button";
      q.className = "term term-q";
      q.dataset.term = it.term;
      // A pinned tip follows its rebuilt button across redraws (PrismTip.refresh in draw()).
      q.setAttribute("data-tip-id", "strip:" + it.term);
      q.setAttribute("aria-label", "What is " + it.word + "?");
      q.textContent = "?";
      li.appendChild(q);
    }
    return li;
  }

  function draw(j) {
    var s = j.summary, n = j.next;
    list.replaceChildren.apply(list, TrainArea.stripItems(s).map(item));
    if (window.PrismTip) window.PrismTip.refresh();
    nextText.textContent = n.text;
    nextLink.textContent = n.label;
    nextLink.href = n.link;
    nextLink.hidden = false;
    nextLine.hidden = !TrainArea.nextShown(n, tab, location.search + location.hash);
    strip.hidden = false;
    if (window.PrismShell) window.PrismShell.show(s);
  }

  // The rows stay in place between polls, so a hover or keyboard focus survives.
  var rows = {};
  function span(cls, parent) { return parent.appendChild(PrismDom.el("span", cls)); }
  function jobRow() {
    var a = document.createElement("a");
    a.className = "tj";
    var head = span("tj-head", a);
    var f = { a: a, kind: span("tj-kind", head), title: span("tj-title", head), state: span("tj-state", a), open: span("tj-open", a) };
    var meter = span("tj-meter", a);
    f.bar = document.createElement("progress");
    f.bar.max = 100;
    meter.appendChild(f.bar);
    f.pct = span("tj-pct", meter);
    f.time = span("tj-time", a);
    f.step = span("tj-step", a);
    return f;
  }
  function fillRow(f, j) {
    var state = j.queued ? "Queued" : j.paused ? "Paused" : "Running";
    f.a.href = j.link;
    f.a.dataset.state = state.toLowerCase();
    // A job whose row is on this page (the Jobs tab's history) points down to it.
    var here = j.link.split("#")[0] === window.location.pathname;
    f.a.setAttribute("aria-label", j.kind + " " + j.title + ", " + state + ", " + (j.queued ? "" : j.percent + "%, ") + j.time + ". " + (here ? "Go to its row in the history" : "Open the " + j.tab + " tab"));
    f.kind.textContent = j.kind;
    f.title.textContent = j.title;
    f.title.title = j.title;
    f.state.textContent = state;
    f.time.textContent = j.time;
    f.bar.value = j.percent;
    f.pct.textContent = j.percent + "%";
    var where = j.step && j.phase ? j.step + ": " + j.phase : j.step || j.phase;
    var text = [where, j.detail].filter(Boolean).join(" · ");
    f.step.textContent = text;
    f.step.hidden = !text;
    f.open.textContent = here ? "Details ↓" : j.tab + " ›";
  }
  function drawJobs(all) {
    var seen = {};
    all.forEach(function (j) {
      seen[j.id] = true;
      if (!rows[j.id]) rows[j.id] = jobRow();
      fillRow(rows[j.id], j);
    });
    Object.keys(rows).forEach(function (id) {
      if (!seen[id]) { rows[id].a.remove(); delete rows[id]; }
    });
    all.forEach(function (j) { jobsBox.appendChild(rows[j.id].a); });
    jobsBox.hidden = !all.length;
    jobsEmpty.hidden = !!all.length;
  }

  // One chain per list (PrismPoll: a chained timeout, never two requests of a list in flight, none
  // while the tab is hidden). A refresh asks the same chain to run now; it never starts another.
  var onQueue = null, jobsNote = null;
  // One line above the list while the server does not answer (the list keeps its last state).
  function jobsOutage(text) {
    if (!jobsBox) return;
    if (!jobsNote) {
      if (!text) return;
      jobsNote = document.createElement("p");
      jobsNote.className = "muted";
      jobsNote.setAttribute("role", "status");
      jobsBox.parentNode.insertBefore(jobsNote, jobsBox);
    }
    jobsNote.textContent = text;
    jobsNote.hidden = !text;
  }
  // Rejects on an answer that is not the list (HTTP error, HTML from a proxy): PrismPoll then backs
  // off (6, 12, ... 30 s) instead of asking every 3 s through an outage, and onError says so.
  function loadJobs() {
    return TrainArea.jobs()
      .then(function (j) {
        jobsOutage("");
        var all = j.all;
        var key = all.map(function (x) { return x.id; }).join();
        drawJobs(all);
        // A job ended or started: the counts and the next step moved too.
        if (onQueue !== null && key !== onQueue) summaryPoller.kick();
        onQueue = key;
        return true;
      });
  }
  // The Jobs tab follows the list (started once its card is there); the other tabs do not read it.
  // While the history follows busy jobs (TrainArea.follow), the list rides that chain instead.
  var jobsPoller = PrismPoll.create({
    run: loadJobs, period: 3000,
    onError: function () { jobsOutage("The server is not answering; this list may be out of date. Trying again shortly."); }
  });

  function load() {
    return PrismFetch.send("/v1/train/summary", { cache: "no-store" })
      .then(function (a) { return a.ok ? a.body : null; })
      .then(function (j) {
        if (!j || !j.summary) return false;
        draw(j);
        // A first count of a large folder is still running.
        return !j.summary.counted;
      })
      .catch(function () { /* the strip stays as it was */ return false; });
  }
  var summaryPoller = PrismPoll.create({ run: load, period: 2000, more: function (again) { return again; } });
  var polls = [summaryPoller];
  function loadAll() { polls.forEach(function (p) { p.kick(); }); }
  document.addEventListener("DOMContentLoaded", function () {
    jobsBox = document.getElementById("train-jobs");
    jobsEmpty = document.getElementById("train-jobs-empty");
    if (!jobsBox) return;
    var rode = TrainArea.ride(function () {
      return loadJobs().catch(function (e) {
        jobsOutage("The server is not answering; this list may be out of date. Trying again shortly.");
        throw e;
      });
    });
    if (rode) { polls.push(rode); return; }
    polls.push(jobsPoller);
    jobsPoller.kick();
  });
  loadAll();
  // Pages that change the counts say so.
  window.addEventListener("train-area:refresh", loadAll);
  // A chain that is running resumes itself when the tab shows; a parked one is asked here.
  document.addEventListener("visibilitychange", function () {
    if (document.hidden) return;
    polls.forEach(function (p) { if (p.state().parked) p.kick(); });
  });
  setInterval(function () { if (!document.hidden) loadAll(); }, 30000);
})();
