// The export card's line about the dataset check's open suggestions (GET /v1/refine `open`: a walk
// of the folder's label files that route keeps 60 s, so a load within the minute walks nothing
// and a save shows within it; the route also reads both reports and the trained models' list,
// kept a few seconds): pure, node-tested (tests/it/js_rules.rs), `globalThis.DatasetOpen`; and
// the export report's lines on the camera days held out for good, `globalThis.DatasetHeldout`; and
// what the X-AnyLabeling import says, `globalThis.DatasetImport`.
(function () {
  'use strict';
  var plural = PrismFmt.plural; // dom.js (loaded first on the page; the node tests load it first too)
  globalThis.DatasetOpen = {
    // `open` = {add, verify, relabel, tighten, frames}: the sentence in three parts (before the
    // link, the link's text, after it), or null when nothing is open.
    line: function (open) {
      if (!open) return null;
      var a = open.add || 0, v = open.verify || 0, r = open.relabel || 0, t = open.tighten || 0;
      var total = a + v + r + t;
      if (!(total > 0)) return null;
      return {
        before: 'The refine check has ' + plural(total, 'open suggestion', 'open suggestions') + ' (' +
          a + ' missing boxes, ' + v + ' labels to verify, ' + r + ' other class, ' + t + ' better boxes) on ' +
          plural(open.frames || 0, 'frame', 'frames') +
          '. An export uses the labels as they are: answer them on the ',
        link: 'Refine tab',
        after: ' first, or export anyway.'
      };
    }
  };

  // The export report's camera days held out for good (`report.heldout`: {listed, added:
  // [{camera, date, reason}], short: [{camera, held, wanted, why}], custom_split?}): the lines to
  // show, [] without. At most LISTED added days are named.
  var LISTED = 10;
  var REASONS = { hash: 'split', 'camera-minimum': 'camera minimum' };
  globalThis.DatasetHeldout = {
    lines: function (h) {
      if (!h) return [];
      var out = [];
      var added = h.added || [];
      var days = plural(h.listed || 0, 'camera day', 'camera days') + ' held out for good';
      if (h.custom_split) {
        out.push(days + '; held out here too. Other split settings add none (only the default split does).');
      } else if (added.length) {
        var named = added.slice(0, LISTED).map(function (d) {
          return d.camera + ' ' + d.date + ' (' + (REASONS[d.reason] || d.reason) + ')';
        });
        if (added.length > LISTED) named.push('and ' + (added.length - LISTED) + ' more');
        out.push(days + '; added this export: ' + named.join(', '));
      } else {
        out.push(days + '; none added this export');
      }
      (h.short || []).forEach(function (s) {
        out.push(s.camera + ': ' + s.held + ' of ' + s.wanted + ' held-out days; ' + s.why);
      });
      return out;
    }
  };

  // The X-AnyLabeling import's report ({imported, same, untouched, unchecked, unmatched, clashes:
  // [{file, frame, revision, why}], notes, errors, warnings}).
  var SHOWN = 50;
  var WHY = {
    changed_since_export: 'its labels changed since the export',
    changed_since_listed: 'its label file was saved again since it was listed',
    no_record: 'no usable record of its export, so it is not known what changed since'
  };
  var files = function (n) { return plural(n, 'file'); };
  globalThis.DatasetImport = {
    // The status lines.
    lines: function (r) {
      var left = [
        r.same && files(r.same) + ' already the same as in Review',
        r.untouched && files(r.untouched) + ' with nothing new since the export or the last import',
        r.unchecked && files(r.unchecked) + ' not checked in X-AnyLabeling',
        r.unmatched && files(r.unmatched) + ' without a frame in the dataset'
      ].filter(Boolean);
      var out = ['Imported ' + plural(r.imported, 'frame') + '.'];
      if (left.length) out.push('Left alone: ' + left.join(', ') + '.');
      var n = (r.clashes || []).length;
      if (n) out.push(files(n) + ' not imported because Review may hold newer work: listed below.');
      return out;
    },
    // The problems under them. The page shows the first ones only, so what concerns the whole
    // folder goes before the lists by file.
    problems: function (r) {
      return (r.notes || []).concat(r.errors || [], r.warnings || []);
    },
    // The entries of the list of clashes, at most SHOWN of them and how many more there are.
    listed: function (clashes) {
      var out = clashes.slice(0, SHOWN).map(function (c) { return c.frame + ': ' + (WHY[c.why] || c.why); });
      if (clashes.length > SHOWN) out.push('and ' + (clashes.length - SHOWN) + ' more');
      return out;
    },
    // The question before "Import anyway", which sends all of them, listed or not.
    question: function (clashes, dir) {
      return 'Replace the work done in Review on ' + plural(clashes.length, 'frame') +
        ' with what the X-AnyLabeling files in ' + dir + ' say? This cannot be undone.';
    },
    // The request's `anyway`: file -> the revision it was listed at.
    anyway: function (clashes) {
      var out = {};
      clashes.forEach(function (c) { out[c.file] = c.revision; });
      return out;
    }
  };
})();

// Dataset tab (/train/dataset): the Export form (POST /v1/review/export), the X-AnyLabeling import
// (POST /v1/review/import) and the Classes card (POST /v1/review/classes, the class picker of
// class-picker.js: the list in order, "hide" (don't want: hide + reject) per class =
// collect.hidden_classes). A class save that leaves reviewed frames with accepted boxes of unwanted
// classes asks, then POST /v1/review/reject-unwanted-reviewed. After an export the Exports and
// coverage cards are read again from the page's own URL. The export card warns when the dataset check left
// open suggestions (`DatasetOpen`, GET /v1/refine). While an export or an import waits for its
// answer, its progress comes from its line on the Jobs list (GET /v1/train/jobs through
// TrainArea.jobs, a PrismPoll chain every 2 s that backs off while the answer is not the list; the
// server lists it as a side job). No inline handlers (CSP); server values
// come from data-*.
(function () {
  'use strict';
  if (typeof document === 'undefined') return; // Node: the pure helper above only
  var root = document.getElementById('dataset-tab');
  if (!root) return;
  var classes = [];
  try { classes = JSON.parse(root.getAttribute('data-classes') || '[]'); } catch (e) { classes = []; }
  var CP = window.ClassPicker || null;
  var CU = CP ? CP.util : null;
  var hiddenClasses = [];
  // Ignoring case, like Review and the server (QA-112).
  function isHiddenName(c) {
    return CU ? CU.isHidden(c, hiddenClasses) : hiddenClasses.indexOf(c) >= 0;
  }
  var catalog = null;
  var classesPicker = null;
  var hideSet = {};   // class -> "don't want" ticked
  var $ = function (id) { return document.getElementById(id); };

  var el = PrismDom.el, report = PrismDom.report, postJson = PrismFetch.postJson;

  // While a POST of `kind` ("Dataset export", "X-AnyLabeling import") waits: its newest line of
  // the Jobs list in `box`, after `lead`. Returns the stop, called before the answer is shown. An
  // answer that is not the list (TrainArea.jobs rejects) leaves the line as it was and backs the
  // poll off.
  function follow(kind, box, lead) {
    var over = false;
    var poller = PrismPoll.create({
      period: 2000,
      run: function () {
        return TrainArea.jobs().then(function (j) {
          if (over) return;
          var mine = j.active.filter(function (l) { return l.kind === kind; }).pop();
          if (!mine) return;
          var where = mine.step && mine.phase ? mine.step + ': ' + mine.phase : mine.step || mine.phase;
          var text = [where, mine.detail].filter(Boolean).join(' · ');
          report(box, [lead + (text ? ' ' + text : '') + ' (' + mine.percent + '%, ' + mine.time + ')']);
        });
      },
      more: function () { return !over; }
    });
    poller.start();
    return function () { over = true; poller.stop(); };
  }

  function list(text) {
    return String(text || '').split(/[,\n]/).map(function (s) { return s.trim(); }).filter(Boolean);
  }

  // The status strip's counts changed.
  function counted() { window.dispatchEvent(new Event('train-area:refresh')); }

  // The Exports and coverage cards as the server sees them now.
  function refreshCards() {
    return fetch(location.pathname, { headers: { Accept: 'text/html' } })
      .then(function (r) { return r.ok ? r.text() : null; })
      .then(function (html) {
        if (!html) return;
        var page = new DOMParser().parseFromString(html, 'text/html');
        ['exports', 'coverage'].forEach(function (id) {
          var now = page.getElementById(id), here = $(id);
          if (now && here) here.replaceWith(document.importNode(now, true));
        });
      })
      .catch(function () { /* the next load shows them */ });
  }

  $('rv-export').addEventListener('submit', function (ev) {
    ev.preventDefault();
    var f = ev.target;
    var box = $('rv-export-msg');
    var formats = Array.prototype.filter.call(f.querySelectorAll('input[name=fmt]'), function (c) { return c.checked; })
      .map(function (c) { return c.value; });
    var body = {
      formats: formats,
      holdout_cameras: list(f.elements.holdout_cameras.value),
      holdout_days: list(f.elements.holdout_days.value),
      holdout_fraction: Number(f.elements.holdout_fraction.value || 0.2),
      benchmark_split: f.elements.benchmark_split.value,
      include_unreviewed: f.elements.include_unreviewed.checked,
      labels: list(f.elements.labels.value),
      include_empty: f.elements.include_empty.checked
    };
    if (f.elements.out_dir.value.trim()) body.out_dir = f.elements.out_dir.value.trim();
    report(box, ['Exporting...']);
    var unfollow = follow('Dataset export', box, 'Exporting:');
    var sent = postJson('/v1/review/export', body);
    sent.then(unfollow, unfollow);
    sent.then(function (j) {
      var r = j.report;
      var per = Object.keys(r.per_class || {}).map(function (k) { return k + ' ' + r.per_class[k]; }).join(', ');
      var lines = [
        'Exported ' + r.frames + ' frame(s) (' + r.train + ' train, ' + r.val + ' held out, ' +
          r.empty_confirmed + ' confirmed empty) to ' + r.out_dir,
        'Boxes per class: ' + (per || 'none') + '; ' + r.hard_negative_boxes + ' rejected box(es) in hard_negatives.json; ' +
          (r.ignore_boxes || 0) + ' unsure / too-small box(es) in ignore.json'
      ];
      var cf = r.class_filter || {};
      if ((cf.labels && cf.labels.length) || cf.include_empty === false) {
        lines.push('Class filter: ' + ((cf.labels && cf.labels.length) ? cf.labels.join(', ') : 'every class') +
          (cf.include_empty === false ? ', without confirmed-empty frames' : ', with confirmed-empty frames') +
          '; ' + (r.filtered_out || 0) + ' reviewed frame(s) left out');
      }
      if (r.unreviewed_frames) lines.push(r.unreviewed_frames + ' unreviewed frame(s) added to the X-AnyLabeling folder');
      if (r.benchmark_dataset) lines.push('Benchmark: blue-onyx-prism benchmark --dataset "' + r.benchmark_dataset + '"');
      lines = lines.concat(globalThis.DatasetHeldout.lines(r.heldout));
      report(box, lines, r.warnings);
      counted();
      return refreshCards();
    }).catch(function (e) { report(box, [e.message]); });
  });

  // The files the last answered import left alone because Review may hold newer work, and the request
  // that found them ("Import anyway" goes to the same folder, whatever the form says by then). Hidden
  // while a request runs; one that fails changes nothing here, so they show again.
  var clashes = [], clashedIn = null;
  function showClashes(list, body) {
    clashes = list;
    clashedIn = body;
    var ul = $('rv-import-clash-list');
    PrismDom.clear(ul);
    globalThis.DatasetImport.listed(list).forEach(function (t) { ul.appendChild(el('li', null, t)); });
    $('rv-import-clashes').hidden = !list.length;
  }

  // One import at a time from this page. The button is not `disabled` meanwhile: that would drop the
  // keyboard's focus from it.
  var importing = false;
  function setImporting(on) {
    importing = on;
    $('rv-import').querySelector('button[type=submit]').setAttribute('aria-disabled', String(on));
  }
  function runImport(body) {
    if (importing) return;
    var box = $('rv-import-msg');
    $('rv-import-clashes').hidden = true;
    setImporting(true);
    report(box, ['Importing...']);
    var unfollow = follow('X-AnyLabeling import', box, 'Importing:');
    var sent = postJson('/v1/review/import', body);
    sent.then(unfollow, unfollow);
    sent.then(function (j) {
      setImporting(false);
      var r = j.report;
      report(box, globalThis.DatasetImport.lines(r), globalThis.DatasetImport.problems(r));
      showClashes(r.clashes || [], body);
      counted();
      return refreshCards();
    }).catch(function (e) {
      setImporting(false);
      report(box, [e.message]);
      $('rv-import-clashes').hidden = !clashes.length;
    });
  }

  $('rv-import').addEventListener('submit', function (ev) {
    ev.preventDefault();
    var f = ev.target;
    runImport({
      dir: f.elements.dir.value.trim(),
      treat_unchecked_as_reviewed: f.elements.treat_unchecked_as_reviewed.checked
    });
  });

  $('rv-import-anyway').addEventListener('click', function () {
    if (!clashes.length || !window.confirm(globalThis.DatasetImport.question(clashes, clashedIn.dir))) return;
    var body = {
      dir: clashedIn.dir,
      treat_unchecked_as_reviewed: clashedIn.treat_unchecked_as_reviewed,
      anyway: globalThis.DatasetImport.anyway(clashes)
    };
    // The button goes with its list: the keyboard and a screen reader continue at the result.
    $('rv-import-msg').focus();
    runImport(body);
  });

  // What a class save rejected on its own (`auto_rejected` of POST /v1/review/classes), or ''.
  function unwantedNote(j) {
    var a = j && j.auto_rejected;
    if (!a || !(a.boxes || 0)) return '';
    var rejected = a.boxes - (a.relabelled || 0);
    var text = 'Rejected ' + rejected + ' pending box(es) of unwanted classes (newly: ' +
      (j.newly_unwanted || []).join(', ') + ') on ' + (a.frames || 0) + ' unreviewed frame(s) (reason other_class).';
    if (a.relabelled) text += ' Renamed ' + a.relabelled + ' box(es) to the class list\'s spelling.';
    if (a.failed && a.failed.length) text += ' ' + a.failed.length + ' frame(s) not changed: ' + a.failed.join('; ');
    return text;
  }

  // `r` = reviewed_with_unwanted {frames, boxes, classes}: asks whether to reject the accepted
  // boxes of unwanted classes on reviewed frames too and appends the outcome to `box`.
  function askReviewedUnwanted(r, box) {
    if (!r || !(r.frames > 0)) return Promise.resolve();
    var text = r.frames + ' reviewed frame(s) have ' + r.boxes + ' accepted box(es) of ' +
      (r.classes || []).join(', ') + '. Reject those too? They are kept as evidence (reason other_class) ' +
      'and the frames stay reviewed; Cancel keeps them as training labels.';
    if (!window.confirm(text)) {
      box.appendChild(el('div', null, 'Reviewed frames left as they are (' + r.frames + ' with boxes of ' +
        (r.classes || []).join(', ') + ').'));
      return Promise.resolve();
    }
    return postJson('/v1/review/reject-unwanted-reviewed', {}).then(function (j) {
      box.appendChild(el('div', null, j.message || ('Rejected ' + (j.boxes || 0) + ' box(es).')));
      if (j.failed && j.failed.length) box.appendChild(el('div', 'error-text', j.failed.join('; ')));
    }).catch(function (e) {
      box.appendChild(el('div', 'error-text', e.message));
    });
  }

  function entries() {
    if (!CU) return [];
    var base = catalog && catalog.entries ? catalog.entries : [];
    var out = CU.mergeEntries(base, classes);
    out.forEach(function (e) {
      if (classes.indexOf(e.name) >= 0) e.in_list = true;
      e.hidden = isHiddenName(e.name);
    });
    return out;
  }

  // Without the picker the comma text field saves as before.
  $('rv-classes').addEventListener('submit', function (ev) {
    ev.preventDefault();
    var box = $('rv-classes-msg');
    var body;
    if (classesPicker) {
      var picked = classesPicker.getSelected();
      if (!picked.length) {
        box.textContent = 'Keep at least one class in the list.';
        box.className = 'form-msg error-text';
        return;
      }
      var change = CU.classChange(classes, picked);
      if (change.idsChange && !window.confirm(
        (change.removed.length ? 'Remove ' + change.removed.join(', ') + ' from the class list. ' : '') +
        (change.reordered ? 'The order of the classes changes. ' : '') +
        'YOLO class ids of later exports change (frames you exported before keep the old ids). Pending boxes of a ' +
        'removed class are rejected on the unreviewed frames; for reviewed frames you are asked next. Continue?')) {
        box.textContent = 'Not saved.';
        box.className = 'form-msg';
        return;
      }
      body = { classes: picked, hidden: picked.filter(function (c) { return hideSet[c]; }) };
    } else {
      body = { classes: list(ev.target.elements.classes.value) };
    }
    postJson('/v1/review/classes', body).then(function (j) {
      classes = j.classes;
      if (j.hidden) hiddenClasses = j.hidden;
      if (catalog) { catalog.classes = classes.slice(); catalog.hidden = hiddenClasses.slice(); }
      hideSet = {};
      classes.forEach(function (c) { hideSet[c] = isHiddenName(c); });
      if (classesPicker) classesPicker.setEntries(entries());
      var lines = [j.message || 'Saved.'];
      var auto = unwantedNote(j);
      if (auto) lines.push(auto);
      box.className = 'form-msg ok-text';
      report(box, lines);
      return askReviewedUnwanted(j.reviewed_with_unwanted, box).then(counted);
    }).catch(function (e) { box.textContent = e.message; box.className = 'form-msg error-text'; });
  });

  function initPicker() {
    var holder = $('rv-classes-picker');
    if (!holder || !CP) return;
    classes.forEach(function (c) { hideSet[c] = isHiddenName(c); });
    classesPicker = CP.create(holder, {
      entries: entries(), selected: classes.slice(), mode: 'full', allowAdd: true,
      extra: function (entry, chip) {
        var lab = el('label', 'cp-extra');
        var cb = document.createElement('input');
        cb.type = 'checkbox';
        cb.checked = !!hideSet[entry.name];
        cb.setAttribute('aria-label', 'Do not want ' + entry.name + ': hide it in Review and reject its pending boxes');
        cb.addEventListener('change', function () { hideSet[entry.name] = cb.checked; });
        lab.appendChild(cb);
        lab.title = "Don't want " + entry.name + ": hide it in Review and reject its pending boxes";
        lab.appendChild(document.createTextNode('hide'));
        chip.appendChild(lab);
      }
    });
    var plain = $('rv-classes').elements.classes;
    if (plain) plain.hidden = true;
  }

  if (CP) {
    CP.fetchCatalog().then(function (c) {
      catalog = c;
      if (Array.isArray(c.classes)) classes = c.classes;
      hiddenClasses = Array.isArray(c.hidden) ? c.hidden : [];
    }).catch(function () { catalog = null; }).then(initPicker);
  }

  // The dataset check's open suggestions, before the Export button: one read of GET /v1/refine
  // (its counts are kept 60 s there: the first load in a minute walks the label files, later
  // ones within it do not). Nothing is shown for none, an unavailable folder or a failed read:
  // the line only warns.
  (function () {
    var line = $('export-open');
    if (!line || !window.DatasetOpen) return;
    PrismFetch.send('/v1/refine', { cache: 'no-store' })
      .then(function (a) { return a.ok ? a.body : null; })
      .then(function (j) {
        if (!j || j.success === false || j.folder_missing) return;
        var parts = window.DatasetOpen.line(j.open);
        if (!parts) return;
        line.textContent = parts.before;
        var a = el('a', null, parts.link);
        a.href = '/train/refine';
        line.appendChild(a);
        line.appendChild(document.createTextNode(parts.after));
        line.hidden = false;
      })
      .catch(function () { /* the line only warns */ });
  })();
})();
