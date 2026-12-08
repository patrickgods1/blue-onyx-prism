// Review tab, the keys (/train/review; loaded before review.js): one table, `KEYS`, and one
// resolver, `resolve`. Everything that names a key reads it from KEYS by action id: the table under
// Panel options and the `?` overlay (`#rv-keys-dialog`), both drawn by `init`; review.js's View
// menu titles, decision-card hints and status lines (`label`, `fill`); the "Keys changed" notice
// (`moved`, `init`'s `notice`). `typing` is whether a field takes a key itself. The class row's
// span (`.rv-key-classes`) is filled by review.js's fillKeyHint. tests/it/js_review_keys.rs runs
// this file in Node.
//
// The keymap follows `ev.key`, not `ev.code`, so a layout's letters stay where its user sees them
// (on AZERTY the letters sit elsewhere than on QWERTY: an accepted limit of the home-row map).
// Letters are lowercased (Caps Lock does not matter) and Shift is read from `shiftKey`; `?`, `[`,
// `]`, `{`, `}` match their character with Shift ignored (the character carries it); the digits
// match `ev.code` (Digit / Numpad: Shift+1-9 and Shift+0 name the key, not the layout's symbol).
(function () {
  'use strict';

  // One record per key binding: {action, key | char | code, shift, ctrl, once, decides, group,
  // text, label, name, more}.
  // - `key`: a letter (lowercase) or a named key ('Enter', 'Delete', 'ArrowLeft', ' ', ...);
  //   `char`: a character matched with Shift ignored; `code`: an `ev.code` pattern (its `label`
  //   names it).
  // - `shift`: true = Shift held, false = not held, 'any' = either. `ctrl`: Ctrl or Cmd held
  //   (never with Alt or Shift: AltGr arrives as Ctrl+Alt, Ctrl+Shift+Z is the browser's redo).
  // - `once`: the action runs once per press; a held key's repeats do nothing (`held`). Every
  //   action that `decides` (changes a box or the frame's file, or the frame shown) is once: most
  //   go on to the next undecided box, so a held one would decide every box of the frame (a held
  //   `4` once relabelled a frame's pots, slippers and gate ornaments as motorcycles and accepted
  //   them), a held save passes its "are you sure" steps, a held next frame walks the folder. Undo
  //   and the arrow nudge change the file too but repeat on purpose (a held key steps). The
  //   toggles o, h (held), the zoom / fit key and the quarter look are once too.
  // - A row of the tables starts at a record with `text` (null: the class row, filled by
  //   fillKeyHint); a record with `more` adds its binding to the row above. `label`: the row's key
  //   column when the bindings alone would not say it (may hold `{action}` placeholders); without
  //   it, the bindings joined. A record without `action` only shows (a pointer gesture, a note):
  //   the resolver never matches it.
  // - `name`: what the action does, in a word or two (the notice says what an old key does now).
  // - `hint`: the key a decision-card button shows when its label is too long for it (`hint`).
  // - `text` may hold `{action}` placeholders, filled with that action's key (`fill`).
  var D = 'Decide', N = 'Navigate', V = 'View';
  var DIGIT = /^(Digit|Numpad)[0-9]$/, SHIFT_DIGIT = /^Digit[1-9]$/;
  var KEYS = [
    { group: D, action: 'accept', key: 'a', shift: false, once: true, decides: true, name: 'accept',
      text: 'accept the selected box (keep a drawn one) and go to the next' },
    { group: D, action: 'reject', key: 'd', shift: false, once: true, decides: true, name: 'reject',
      text: 'reject the selected box (delete a drawn one) and go to the next' },
    { group: D, action: 'park', key: 't', shift: true, once: true, decides: true, name: 'real, parked',
      text: 'real, parked: accept the selected box and remember its spot, so that auto-label runs accept it there (a VLM no stays flagged); not on drawn boxes' },
    { group: D, action: 'class', code: DIGIT, shift: false, once: true, decides: true, name: 'class',
      label: '1-9, 0', hint: '1-9', text: null },
    { group: D, action: 'duplicate', key: 'x', shift: false, once: true, decides: true, name: 'duplicate',
      text: 'reject the selected box as a duplicate of the box it overlaps (stacked, nested or partly overlapping)' },
    { group: D, action: 'keep-best', key: 'x', shift: true, once: true, decides: true, name: 'keep the best of stacks',
      text: 'stacked boxes: keep the best of each stack, reject the others as duplicates' },
    { group: D, action: 'suggest-yes', key: 'e', shift: false, once: true, decides: true, name: 'suggestion yes',
      text: 'overlap suggestion: accept the one on screen (drops the box marked drop?, as a duplicate; or keeps both as two objects). {suggest-no} or anything else ignores it' },
    { group: D, label: '{suggest-yes} (dataset check)',
      text: 'once no overlap suggestion is on screen, accept the dataset check\'s suggestion (strongest first): add the dashed box, take the other class or the tighter box, or keep a label no model found. Doing anything else leaves it open' },
    { group: D, action: 'suggest-no', key: 'r', shift: false, once: true, decides: true, name: 'suggestion no',
      text: 'dataset check suggestion: no (not an object, keep the label or the box as they are, or dismiss "no model found"); remembered, the next check does not ask again. Overlap suggestion: ignore it on this visit (the next suggestion comes up; nothing on the frame changes)' },
    { group: D, action: 'unsure', key: 't', shift: false, once: true, decides: true, name: 'unsure',
      text: 'unsure: a real object you cannot name for sure: kept out of training, its frame goes to held-out only, ignored by the benchmark (?! on the box); again: not unsure' },
    { group: D, action: 'reason', code: SHIFT_DIGIT, shift: true, once: true, decides: true, name: 'reject reason',
      label: 'Shift+1-9', text: 'after a rejection, or on a rejected box: why it was wrong (optional; nothing there, insect / web, rain / snow, IR glare, reflection, part of the scene, other object, too small, duplicate). Too small is also a button in the decision card: a real object too small to label, no negative, treated like unsure' },
    { group: D, action: 'accept-likely', key: 'c', shift: false, once: true, decides: true, name: 'accept likely',
      text: 'accept likely: every likely (★) box on the frame; the others stay pending' },
    { group: D, action: 'accept-proposals', key: 'a', shift: true, once: true, decides: true, name: 'accept proposals',
      text: 'accept proposals: the pending boxes saving would accept (flagged ? boxes and hints stay pending)' },
    { group: D, action: 'reject-rest', key: 'd', shift: true, once: true, decides: true, name: 'reject the rest',
      text: 'reject the rest: every box still undecided, the way to clear the unlikely boxes' },
    { group: D, action: 'empty', key: 'e', shift: true, once: true, decides: true, name: 'confirmed empty',
      text: 'confirmed empty (rejects every box); again: not empty' },
    { group: D, action: 'delete', key: 'Delete', shift: 'any', once: true, decides: true, name: 'delete',
      label: 'Delete', text: 'delete a drawn box, reject a model box (Backspace too)' },
    { action: 'delete', key: 'Backspace', shift: 'any', once: true, decides: true, more: true },
    { group: D, action: 'undo', key: 'z', shift: false, name: 'undo', text: 'undo' },
    { action: 'undo', key: 'z', shift: false, ctrl: true, more: true },
    { group: D, action: 'save', key: 's', shift: false, once: true, decides: true, name: 'save & next',
      text: 'save & next; flagged (?) boxes need a decision first, then it asks about boxes not checked yet and "Anything missing?" (Panel options)' },
    { action: 'save', key: 'Enter', shift: 'any', once: true, decides: true, more: true },
    { action: 'save', key: 's', shift: false, ctrl: true, once: true, decides: true, more: true },
    { group: D, label: 'drag', text: 'on an edge or corner of the selected box (it lights up under the pointer): resize; inside it: move; elsewhere: draw a box' },
    { group: D, action: 'nudge', key: 'ArrowLeft', shift: 'any', name: 'move the box', label: 'arrows',
      text: 'move the selected box 1 px (Shift: 10 px)' },
    { action: 'nudge', key: 'ArrowRight', shift: 'any', more: true },
    { action: 'nudge', key: 'ArrowUp', shift: 'any', more: true },
    { action: 'nudge', key: 'ArrowDown', shift: 'any', more: true },
    { group: D, label: '', text: 'The next box is the next likely (★) one, then the next flagged (?) one, then the next pending one, then each accepted / rejected box not checked yet (check pass, marked to check).' },

    { group: N, action: 'next-box', key: 'w', shift: false, name: 'next box', label: '{next-box} / {prev-box}',
      text: 'select the next / previous box' },
    { action: 'prev-box', key: 'q', shift: false, name: 'previous box', more: true },
    { group: N, action: 'escape', key: 'Escape', shift: 'any', name: 'no box selected',
      text: 'no box selected (during the quarter look: the whole frame first)' },
    { group: N, action: 'next-frame', key: 'g', shift: false, once: true, decides: true, name: 'next frame',
      text: 'next frame without saving (after Back: the frame you came from)' },
    { group: N, action: 'prev-frame', key: 'g', shift: true, once: true, decides: true, name: 'previous frame',
      text: 'back to the previous frame of this session (as saved)' },
    { group: N, action: 'zoom-fit', key: 'f', shift: false, once: true, name: 'zoom to box / fit',
      text: 'zoom to the selected box and follow the selection (the next box, the next frame); pressed again, or after zooming or panning by hand: fit, the whole frame, for the next boxes and frames too' },
    { group: N, action: 'quarter', key: 'q', shift: true, once: true, name: 'quarter look',
      text: 'while "Anything missing?" asks: zoom to the top-left, top-right, bottom-left and bottom-right quarter in turn, then the whole frame again (small, distant objects are the ones most often missed; drawing works there, {save} saves)' },
    { group: N, label: 'wheel', text: 'zoom about the pointer (up to 16x; sharp pixels from 3x on screen); after zooming or panning by hand the next box is zoomed to, and that stays the choice until {zoom-fit} fits' },
    { group: N, action: 'pan', key: ' ', shift: 'any', name: 'pan', label: 'right / middle drag, Space + drag', text: 'pan' },
    { group: N, label: 'overview', text: 'drag the outlined part to pan, the wheel zooms there; click a box to select it, elsewhere to move the view there' },

    { group: V, action: 'image', key: 'v', shift: false, name: 'image mode',
      text: 'image (view only): auto, off, bright, bright + equalised; auto = bright + equalised on night / IR frames' },
    { group: V, action: 'darker', char: '[', name: 'brightness down', label: '{darker} / {brighter}',
      text: 'image brightness down / up (view only; the View menu has the slider): lifts or deepens the shadows, never clips the highlights' },
    { action: 'brighter', char: ']', name: 'brightness up', more: true },
    { group: V, action: 'flatter', char: '{', name: 'contrast down', label: '{flatter} / {steeper}',
      text: 'image contrast down / up (Shift+[ / ]; view only; the View menu has the slider), about the frame\'s median level (a dark frame does not go black)' },
    { action: 'steeper', char: '}', name: 'contrast up', more: true },
    { group: V, action: 'image-reset', code: /^Digit0$/, shift: true, name: 'reset image', label: 'Shift+0',
      text: 'image back to auto, brightness and contrast 0' },
    { group: V, action: 'spotlight', key: 'b', shift: false, name: 'spotlight',
      text: 'spotlight on / off: the frame dimmed outside the selected box, the other boxes faint' },
    { group: V, action: 'overview', key: 'o', shift: false, once: true, name: 'overview place',
      text: 'the overview of the whole frame: at the top of the side panel, or in a corner of the frame (wide screens; kept for your next visits)' },
    { group: V, action: 'hide', key: 'h', shift: false, once: true, name: 'hide boxes', label: '{hide} (hold)',
      text: 'hide the boxes' },
    { group: V, action: 'labels', key: 'l', shift: false, name: 'labels', text: 'labels on the boxes on / off' },
    { group: V, action: 'hidden', key: 'i', shift: false, name: 'hidden boxes',
      text: 'show / put away the hidden boxes of this frame (low-score auto boxes and boxes at spots you rejected, dimmed; accepting one makes it a label)' },
    { group: V, action: 'keys', char: '?', name: 'this list', text: 'this list (Esc closes it)' }
  ];
  var GROUPS = [D, N, V];

  function bound(r) { return !!r.action && (r.key != null || r.char != null || !!r.code); }

  // The label of one binding: a letter lowercase ('a'), with Shift 'Shift+A', with Ctrl / Cmd
  // 'Ctrl/Cmd+S'; a character as it is; a code by its record's label; a named key by its name.
  var NAMED = { ' ': 'Space', Escape: 'Esc', ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' };
  function bindingLabel(r) {
    if (r.code) return r.label;
    if (r.char != null) return r.char;
    var k = r.key;
    if (k.length === 1 && k !== ' ') {
      if (r.ctrl) return 'Ctrl/Cmd+' + k.toUpperCase();
      return r.shift === true ? 'Shift+' + k.toUpperCase() : k;
    }
    return NAMED[k] || k;
  }

  // The key of `action` as a hint or a sentence names it: its first binding ('d', 'Shift+X',
  // 'Shift+1-9', 'Esc'). '' for an unknown action (tests check every one review.js names).
  function label(action) {
    for (var i = 0; i < KEYS.length; i++) {
      if (KEYS[i].action === action && bound(KEYS[i])) return bindingLabel(KEYS[i]);
    }
    return '';
  }

  // The key a decision-card button shows for `action`: its `hint` ('1-9' for the class digits),
  // else its label.
  function hint(action) {
    var r = KEYS.filter(function (x) { return x.action === action && x.hint; })[0];
    return r ? r.hint : label(action);
  }

  // Every binding of `action`, joined ('s, Enter, Ctrl/Cmd+S').
  function labels(action) {
    return KEYS.filter(function (r) { return r.action === action && bound(r); }).map(bindingLabel).join(', ');
  }

  // `text` with each `{action}` replaced by that action's key (an unknown one stays as written).
  function fill(text) {
    return String(text).replace(/\{([a-z-]+)\}/g, function (m, a) { return label(a) || m; });
  }

  // The rows of the tables, in order: {group, key (the key column; '' for a note), text (null:
  // the class row)}.
  function rows() {
    var out = [];
    KEYS.forEach(function (r) {
      if (r.more) {
        var last = out[out.length - 1];
        if (last.label == null) last.keys.push(bindingLabel(r));
        return;
      }
      out.push({ group: r.group, keys: bound(r) ? [bindingLabel(r)] : [], label: r.label, text: r.text });
    });
    return out.map(function (o) {
      return {
        group: o.group,
        key: o.label != null ? fill(o.label) : o.keys.join(', '),
        text: o.text == null ? null : fill(o.text)
      };
    });
  }

  // A field that takes the key itself. A checkbox / radio does not (the "Confirmed empty" box
  // keeps focus after a click); a box's class select takes only its own navigation keys.
  function typing(t, k) {
    var tag = t && t.tagName;
    if (tag === 'INPUT') return !/^(checkbox|radio|button|submit|reset)$/.test(t.type);
    if (tag === 'SELECT' && t.classList.contains('bx-label')) {
      return /^(Arrow(Up|Down|Left|Right)|Enter| |Home|End|PageUp|PageDown|Tab)$/.test(k);
    }
    return tag === 'TEXTAREA' || tag === 'SELECT' || !!(t && t.isContentEditable);
  }

  function shiftOk(r, ev) { return r.shift === 'any' || (r.shift === true) === !!ev.shiftKey; }
  function isLetter(k) { return k.length === 1 && k !== ' '; }

  // Whether binding `r` names the key of `ev` (Ctrl / Cmd checked by the caller).
  function names(r, ev) {
    var k = ev.key || '';
    if (r.char != null) return k === r.char;
    if (r.code) return r.code.test(ev.code || '') && shiftOk(r, ev);
    if (isLetter(r.key)) return isLetter(k) && k.toLowerCase() === r.key && shiftOk(r, ev);
    return k === r.key && shiftOk(r, ev);
  }

  function value(v) { return typeof v === 'function' ? v() : v; }

  // Whether `action` acts once per press.
  function once(action) {
    return KEYS.some(function (r) { return r.action === action && r.once; });
  }

  // What the key of keydown `ev` does on the Review page: an action id; 'held', a repeat of a
  // once action (the page swallows the key, preventDefault, and does nothing); or null, the key
  // stays the browser's (no preventDefault). `s`, the page's state (a function is asked only when
  // the key needs it):
  //   dialog   a dialog is open: every key is its own;
  //   reason   a box Shift+1-9 would give a reason to;
  //   quarter  "Anything missing?" asks (Shift+Q looks in quarters);
  //   selected a box is selected (the arrows move it);
  //   canvas   the pointer or the focus is on the frame (Space pans);
  //   route    (function of 'suggest-yes' / 'suggest-no') the suggestion route
  //            (ReviewRules.suggestionKey): 'none' leaves the key to the browser.
  // Order: a field that takes the key, an open dialog, Alt (AltGr is Ctrl+Alt: it never saves or
  // undoes), Ctrl / Cmd (only S and Z, never with Shift), Enter / Space on a button, then the table.
  function resolve(ev, s) {
    s = s || {};
    var t = ev.target, k = ev.key || '';
    if (typing(t, k)) return null;
    if (value(s.dialog)) return null;
    if (ev.altKey) return null;
    var ctrl = !!(ev.ctrlKey || ev.metaKey);
    if (ctrl && ev.shiftKey) return null;
    // Held on a button, Enter clicks it again per repeat, and a second Save is "save anyway": the
    // repeats are swallowed. Else Enter and Space on a button, a summary or a checkbox are its own.
    if (!ctrl && t && /^(BUTTON|SUMMARY|INPUT)$/.test(t.tagName) && (k === 'Enter' || k === ' ')) {
      return ev.repeat && t.tagName === 'BUTTON' ? 'held' : null;
    }
    var r = null;
    for (var i = 0; i < KEYS.length && !r; i++) {
      if (bound(KEYS[i]) && !!KEYS[i].ctrl === ctrl && names(KEYS[i], ev)) r = KEYS[i];
    }
    if (!r) return null;
    var a = r.action;
    if (a === 'reason' && !value(s.reason)) return null;
    if (a === 'quarter' && !value(s.quarter)) return null;
    if (a === 'nudge' && !value(s.selected)) return null;
    if (a === 'pan' && !value(s.canvas)) return null;
    if ((a === 'suggest-yes' || a === 'suggest-no') && (!s.route || s.route(a) === 'none')) return null;
    return ev.repeat && once(a) ? 'held' : a;
  }

  // Whether keyup `ev` lets go of `action`'s key (Shift either way: the key, not the chord).
  function lifts(ev, action) {
    var k = ev.key || '';
    return KEYS.some(function (r) {
      if (r.action !== action || r.ctrl || r.key == null) return false;
      return isLetter(r.key) ? isLetter(k) && k.toLowerCase() === r.key : k === r.key;
    });
  }

  // The zoom / fit key, one key for both. `v`: {follow: the view follows the selection (zoomed to
  // it), custom: zoomed or panned by hand, quarter: the quarter look is on}. Any of them: 'fit'
  // (after a hand zoom the key is the way back to the whole frame). Else 'zoom': to the selected
  // box, following the selection.
  function zoomOrFit(v) {
    return v && (v.follow || v.custom || v.quarter) ? 'fit' : 'zoom';
  }

  // ---- "Keys changed" (shown once) ----
  // The keys of the earlier keymap that moved: [old key, what it did, the actions it is now]. The
  // first five are keys that now do a different write: they lead.
  var MOVED = [
    ['d', 'unsure', ['unsure']],
    ['r', 'reject', ['reject']],
    ['t', 'real, parked', ['park']],
    ['e', 'confirmed empty', ['empty']],
    ['x', 'zoom to box', ['zoom-fit']],
    ['j / k', 'next / previous box', ['next-box', 'prev-box']],
    ['n', 'next frame', ['next-frame']],
    ['p', 'previous frame', ['prev-frame']],
    ['f', 'fit', ['zoom-fit']],
    ['Shift+R', 'reject the rest', ['reject-rest']],
    ['u', 'duplicate', ['duplicate']],
    ['Shift+U', 'keep the best of stacks', ['keep-best']],
    ['y', 'suggestion yes', ['suggest-yes']],
    ['w', 'suggestion no', ['suggest-no']],
    ['q', 'quarter look', ['quarter']],
    ['b', 'image mode', ['image']],
    ['v', 'spotlight', ['spotlight']]
  ];
  var NOTICE_FLAG = 'prism.review.keys-v2';

  // The name of what plain key `key` (a letter, no Shift) does now; '' for nothing.
  function nowDoes(key) {
    var r = KEYS.filter(function (x) { return bound(x) && !x.ctrl && x.key === key && x.shift === false; })[0];
    if (!r) return '';
    var named = KEYS.filter(function (x) { return x.action === r.action && x.name; })[0];
    return named ? named.name : '';
  }

  // The notice's rows: {old, what, now (its key or keys now), then (what the old key does now;
  // '' when it does nothing or is not one letter)}.
  function moved() {
    return MOVED.map(function (m) {
      return {
        old: m[0],
        what: m[1],
        now: m[2].map(label).join(' / '),
        then: /^[a-z]$/.test(m[0]) ? nowDoes(m[0]) : ''
      };
    });
  }

  // Whether the notice shows now: not seen yet, and a mouse or trackpad is there (`pointer`) or a
  // key was pressed (`keyed`: a tablet with a keyboard). Never on touch alone.
  function noticeDue(seen, pointer, keyed) { return !seen && !!(pointer || keyed); }

  // Draws the key table and the overlay and wires the overlay. `c`: `el`, `button` (dom.js /
  // review.js), `dialog` (the overlay), `canvas` (the focus after it closes) and `keysBtn` (the
  // Keys ? button, may be null); for the notice `noticeDialog` (may be null: no notice), `storage`
  // (localStorage; may be null or throw) and `pointer` (a mouse or trackpad is there; may be a
  // function). Returns `open` (the `?` key) and `notice` ({due(keyed), show()}).
  function init(c) {
    var el = c.el, button = c.button, keysDialog = c.dialog, canvas = c.canvas, keysBtn = c.keysBtn;

    function keyRows(tbody, group, withId) {
      rows().forEach(function (k) {
        if (group && k.group !== group) return;
        var tr = el('tr');
        tr.appendChild(el('td', null, k.key));
        var td = el('td');
        if (k.text == null) {
          td.appendChild(document.createTextNode('class 1-10'));
          var span = el('span', 'rv-key-classes');
          if (withId) span.id = 'rv-key-classes';
          td.appendChild(span);
          td.appendChild(document.createTextNode(': relabel the selected box (accepting it) and go to the next, else the class of new boxes; the bar\'s It\'s a… lists them all'));
        } else td.textContent = k.text;
        if (!k.key) td.className = 'muted';
        tr.appendChild(td);
        tbody.appendChild(tr);
      });
    }

    function renderKeys() {
      var tbody = document.querySelector('.review-keys tbody');
      if (tbody) {
        tbody.textContent = '';
        GROUPS.forEach(function (g) {
          var tr = el('tr', 'rv-keys-group');
          var th = el('th', null, g);
          th.colSpan = 2;
          tr.appendChild(th);
          tbody.appendChild(tr);
          keyRows(tbody, g, true);
        });
      }
      keysDialog.textContent = '';
      // Close first: the dialog focuses it on open, and it should not scroll the list to its end.
      var head = el('div', 'rv-keys-head');
      head.appendChild(el('h3', null, 'Keyboard'));
      head.appendChild(button('Close', function () { keysDialog.close(); }, 'secondary'));
      keysDialog.appendChild(head);
      var cols = el('div', 'rv-keys-cols');
      GROUPS.forEach(function (g) {
        var col = el('section');
        col.appendChild(el('h4', null, g));
        var t = el('table', 'review-keys');
        var tb = el('tbody');
        keyRows(tb, g, false);
        t.appendChild(tb);
        col.appendChild(t);
        cols.appendChild(col);
      });
      keysDialog.appendChild(cols);
    }

    function openKeys() {
      if (keysDialog.open) return;
      if (keysDialog.showModal) keysDialog.showModal(); else keysDialog.setAttribute('open', '');
    }
    keysDialog.addEventListener('click', function (ev) { if (ev.target === keysDialog) keysDialog.close(); });
    keysDialog.addEventListener('close', function () { canvas.focus({ preventScroll: true }); });
    if (keysBtn) keysBtn.addEventListener('click', openKeys);
    renderKeys();
    return { open: openKeys, notice: notice(c) };
  }

  // The "Keys changed" notice: a dialog in the overlay's style listing every moved key, old ->
  // new, shown once. Closing it any way (Got it, Esc, a click on its backdrop) sets the flag in
  // localStorage; without storage it shows once per page load. While it is open the page's keys do
  // nothing (an open dialog), so no key acts before it was seen.
  function notice(c) {
    var d = c.noticeDialog, el = c.el, store = c.storage, shown = false;
    function seen() {
      if (shown) return true;
      try { return !!store && store.getItem(NOTICE_FLAG) === '1'; } catch (e) { return false; }
    }
    function build() {
      d.textContent = '';
      var head = el('div', 'rv-keys-head');
      head.appendChild(el('h3', null, 'Review keys changed'));
      head.appendChild(c.button('Got it', function () { d.close(); }, 'secondary'));
      d.appendChild(head);
      d.appendChild(el('p', 'muted', 'The keys moved to the home row. The first five now do something else.'));
      var t = el('table', 'review-keys'), tb = el('tbody');
      moved().forEach(function (m) {
        var tr = el('tr');
        tr.appendChild(el('td', null, m.old + ' → ' + m.now));
        tr.appendChild(el('td', null, m.what + (m.then ? ' (' + m.old + ' now: ' + m.then + ')' : '')));
        tb.appendChild(tr);
      });
      var tr = el('tr');
      tr.appendChild(el('td', null, 'new'));
      tr.appendChild(el('td', null, labels('save').split(', ').pop() + ' saves & next, ' + labels('undo').split(', ').pop() + ' undoes'));
      tb.appendChild(tr);
      t.appendChild(tb);
      d.appendChild(t);
      d.appendChild(el('p', 'muted', fill('{keys} lists every key.')));
    }
    if (d) {
      d.addEventListener('click', function (ev) { if (ev.target === d) d.close(); });
      d.addEventListener('close', function () {
        try { if (store) store.setItem(NOTICE_FLAG, '1'); } catch (e) { /* once per page load */ }
        if (c.canvas) c.canvas.focus({ preventScroll: true });
      });
    }
    return {
      // Whether it shows now (`keyed`: a key that would act was pressed).
      due: function (keyed) { return !!d && noticeDue(seen(), value(c.pointer), keyed); },
      show: function () {
        if (!d || d.open) return;
        shown = true;
        build();
        if (d.showModal) d.showModal(); else d.setAttribute('open', '');
      }
    };
  }

  globalThis.ReviewKeys = {
    KEYS: KEYS, GROUPS: GROUPS, MOVED: MOVED, NOTICE_FLAG: NOTICE_FLAG,
    typing: typing, resolve: resolve, once: once, lifts: lifts, label: label, hint: hint, labels: labels, fill: fill,
    rows: rows, zoomOrFit: zoomOrFit, moved: moved, noticeDue: noticeDue, init: init
  };
})();
