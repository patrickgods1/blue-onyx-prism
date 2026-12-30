// Review tab, Rescan folder (/train/review; loaded before review.js): POST /v1/review/rescan, its
// report under the folder form (index lines added, strays, unreadable folders; "Add the index
// lines" posts `repair_index`), then the counts and the frame on screen again, its unsaved edits
// kept. `init` takes from review.js `$`, `postJson`, `loadNext`, `loadFrame`, `current` (the
// labels answer on screen), `edited` (it has unsaved edits) and `whenFree` (the refresh waits for a
// save); it wires the button.
(function () {
  'use strict';

  function init(c) {
    var $ = c.$, postJson = c.postJson, loadNext = c.loadNext, loadFrame = c.loadFrame;
    var current = c.current, edited = c.edited;

    // Rescan: the server reads the folder again (new frames, label files changed outside the app);
    // then the page refreshes without dropping unsaved edits.
    function rescanMessage(box, j, repair) {
      box.textContent = '';
      box.className = 'form-msg ok-text';
      var dir = j.dir || '';
      var first = document.createElement('div');
      first.textContent = j.indexed
        ? 'Rescanned ' + dir + ': reading it again, the counts update as it goes.'
        : 'Rescanned ' + dir + '.';
      box.appendChild(first);
      var rp = j.repaired;
      if (rp) {
        var done = document.createElement('div');
        done.textContent = 'Added ' + rp.added + (rp.added === 1 ? ' index line' : ' index lines') +
          ' in ' + rp.days + (rp.days === 1 ? ' day folder.' : ' day folders.');
        box.appendChild(done);
        if (rp.skipped > 0) {
          var sk = document.createElement('div');
          sk.className = 'error-text';
          sk.textContent = rp.skipped + (rp.skipped === 1 ? ' frame was' : ' frames were') +
            ' left out, its sidecar is unusable' + (rp.skipped_sample && rp.skipped_sample[0] ? ': ' + rp.skipped_sample[0] : '') + '.';
          box.appendChild(sk);
        }
        if (rp.failed_days > 0) {
          var fl = document.createElement('div');
          fl.className = 'error-text';
          fl.textContent = rp.failed_days + (rp.failed_days === 1 ? ' folder or file' : ' folders or files') +
            ' could not be done' + (rp.failed_sample && rp.failed_sample[0] ? ' (' + rp.failed_sample[0] + ')' : '') +
            '. Rescan with the button again to retry.';
          box.appendChild(fl);
        }
      }
      var st = j.strays || {};
      if (st.unlisted > 0) {
        var ul = document.createElement('div');
        var ex = st.unlisted_sample && st.unlisted_sample[0] ? ', e.g. ' + st.unlisted_sample[0] : '';
        ul.appendChild(document.createTextNode(st.unlisted + (st.unlisted === 1 ? ' frame has' : ' frames have') +
          ' its image and sidecar but no index line' + ex + ' (a copy of the folder that missed index.jsonl leaves them so). '));
        if (repair) {
          var btn = document.createElement('button');
          btn.type = 'button';
          btn.className = 'btn';
          btn.textContent = 'Add the index lines';
          btn.addEventListener('click', function () { repair(btn); });
          ul.appendChild(btn);
        }
        box.appendChild(ul);
      }
      if (st.count > 0) {
        var line = document.createElement('div');
        var e = st.sample && st.sample[0] ? ', e.g. ' + st.sample[0] : '';
        line.appendChild(document.createTextNode(st.count + (st.count === 1 ? ' image here is' : ' images here are') +
          ' not in the dataset layout (no sidecar, or not in a day folder)' + e + '. Copy ' +
          (st.count === 1 ? 'it' : 'them') + ' to a folder outside this one, then use '));
        var a = document.createElement('a');
        a.href = '/train/import';
        a.textContent = 'Import';
        line.appendChild(a);
        line.appendChild(document.createTextNode('.'));
        box.appendChild(line);
      }
      if (st.unreadable > 0) {
        var u = document.createElement('div');
        u.textContent = st.unreadable + (st.unreadable === 1 ? ' folder or file' : ' folders or files') + ' could not be read.';
        box.appendChild(u);
      }
    }
    // After a rescan: counts and lists again, the frame on screen and its edits kept.
    function refreshAfterRescan() {
      var cur = current();
      var frame = cur ? cur.frame : null;   // `cur` changes while this runs
      if (!frame) return loadNext();
      if (edited()) return loadNext(null, null, true, frame);
      // A frame gone from disk: the queue's next, unless edits began meanwhile (they stay).
      return loadFrame(frame, 'reopen').then(function () {
        return loadNext(null, null, true, frame);
      }, function () { return edited() ? loadNext(null, null, true, frame) : loadNext(); });
    }
    var rescanBtn = $('rv-rescan');
    if (rescanBtn) {
      rescanBtn.addEventListener('click', function () {
        if (rescanBtn.disabled) return;
        var label = rescanBtn.textContent;
        var box = $('rv-folder-msg');
        var restore = function () {
          rescanBtn.disabled = false;
          rescanBtn.removeAttribute('aria-busy');
          rescanBtn.textContent = label;
        };
        rescanBtn.disabled = true;
        rescanBtn.setAttribute('aria-busy', 'true');
        rescanBtn.textContent = 'Rescanning\u2026';
        box.textContent = 'Rescanning\u2026';
        box.className = 'form-msg';
        var run = function (body, btn) {
          if (btn) { btn.disabled = true; rescanBtn.disabled = true; rescanBtn.setAttribute('aria-busy', 'true'); }
          box.textContent = body.repair_index ? 'Adding index lines…' : 'Rescanning…';
          box.className = 'form-msg';
          return postJson('/v1/review/rescan', body).then(function (j) {
            rescanMessage(box, j, function (b) { run({ repair_index: true }, b).then(restore); });
            return c.whenFree(refreshAfterRescan);
          }).catch(function (e) {
            box.textContent = e.message;
            box.className = 'form-msg error-text';
          });
        };
        run({}, null).then(restore);
      });
    }
  }

  globalThis.ReviewRescan = { init: init };
})();
