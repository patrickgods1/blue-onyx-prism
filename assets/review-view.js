// Review tab, the view-only image setting (/train/review; loaded before review.js): the image mode
// (`v`: auto, off, bright, bright + equalised), View's Brightness and Contrast sliders (`[` `]`,
// `{` `}`; Shift+0 resets) and the adjusted copy of the frame the canvas and the overview draw
// (viewSource, through ReviewTouch.viewLut). View only: the saved frame never changes. `init`
// takes from review.js `$`, `say`, `draw`, `queueDraw`, `setText`, `prefJson` / `setPrefJson`
// (the setting is kept per viewer), `current` (the labels answer on screen, for its scene) and
// `image` (the frame image); it wires the two sliders and returns what the keys, the View menu and
// the drawing use (`viewGen`: the adjusted frame's repaints, the overview's cache key).
(function () {
  'use strict';

  function init(c) {
    var $ = c.$, say = c.say, draw = c.draw, queueDraw = c.queueDraw, setText = c.setText;
    var prefJson = c.prefJson, setPrefJson = c.setPrefJson, current = c.current, image = c.image;

    // View-only image setting (ReviewTouch.viewSettings / viewLut): `mode` auto (bright + equalised
    // on night / IR frames, else off), off, bright (levels stretched, lifted), eq (histogram
    // equalised); `brightness` and `contrast` (-100 .. 100; View's sliders, [ ] and { }) on top.
    // Kept per viewer, the same from frame to frame.
    var imgView = globalThis.ReviewTouch.viewSettings(null);
    try { imgView = globalThis.ReviewTouch.viewSettings(prefJson('view')); } catch (e) { /* the defaults */ }
    // The adjusted frame (viewSource), only while the setting is not neutral: {img, w, h, canvas,
    // c (its context), orig (the frame's pixels, read once per frame), out (one ImageData, written
    // through the table at each change), hist, n, mode, b, k (the setting it shows; k the contrast),
    // bad (the frame cannot be read back)}. `viewGen` counts its repaints (the overview's cache key).
    var viewCache = null, viewGen = 0;
    var viewTable = new Uint8ClampedArray(256), viewHist = new Float64Array(256);

    function darkScene() {
      var cur = current();
      var s = cur && cur.record && cur.record.scene;
      return s === 'night' || s === 'ir';
    }

    // The mode in effect on this frame: `auto` is bright + equalised on night / IR frames.
    function imgMode() {
      return imgView.mode === 'auto' ? (darkScene() ? 'eq' : 'off') : imgView.mode;
    }

    var IMG_NAMES = { off: 'off', bright: 'bright', eq: 'bright + equalised' };

    // A slider's level as shown: +20, −20, 0.
    function signedLevel(v) { return v > 0 ? '+' + v : (v < 0 ? '−' + (-v) : '0'); }

    // "Enhance: auto (off) · B+20 C+10" (the brightness and contrast only when set): the button,
    // View's item and the status line say the same.
    function imgLabel() {
      var adj = (imgView.brightness ? 'B' + signedLevel(imgView.brightness) : '') +
        (imgView.brightness && imgView.contrast ? ' ' : '') + (imgView.contrast ? 'C' + signedLevel(imgView.contrast) : '');
      return 'Enhance: ' + (imgView.mode === 'auto' ? 'auto (' + IMG_NAMES[imgMode()] + ')' : IMG_NAMES[imgView.mode]) +
        (adj ? ' · ' + adj : '');
    }

    function saveImgView() {
      setPrefJson('view', imgView);
    }

    // View's Brightness and Contrast sliders, each with its value; they follow the keys.
    var brightIn = $('rv-bright'), contrastIn = $('rv-contrast');
    var brightOut = $('rv-bright-val'), contrastOut = $('rv-contrast-val');
    function syncSliders() {
      if (brightIn && Number(brightIn.value) !== imgView.brightness) brightIn.value = String(imgView.brightness);
      if (contrastIn && Number(contrastIn.value) !== imgView.contrast) contrastIn.value = String(imgView.contrast);
      setText(brightOut, signedLevel(imgView.brightness));
      setText(contrastOut, signedLevel(imgView.contrast));
    }

    // A new setting from a key or a View button: kept, said once, drawn.
    function setImgView(mode, brightness, contrast) {
      imgView.mode = mode;
      imgView.brightness = globalThis.ReviewTouch.viewLevel(brightness);
      imgView.contrast = globalThis.ReviewTouch.viewLevel(contrast);
      saveImgView();
      syncSliders();
      say(imgLabel() + '. View only: the frame is not changed.');
      draw();
    }

    // `v`: auto -> off -> bright -> bright + equalised -> auto.
    function cycleImg() {
      var order = ['auto', 'off', 'bright', 'eq'];
      setImgView(order[(order.indexOf(imgView.mode) + 1) % order.length], imgView.brightness, imgView.contrast);
    }

    // `[` / `]`: brightness -10 / +10; `{` / `}`: contrast. On the sliders' steps of 5 (a brightness
    // converted from an older page's gamma may be between them).
    function onStep(v, d) { return Math.round((v + 10 * d) / 5) * 5; }
    function stepBrightness(d) { setImgView(imgView.mode, onStep(imgView.brightness, d), imgView.contrast); }
    function stepContrast(d) { setImgView(imgView.mode, imgView.brightness, onStep(imgView.contrast, d)); }

    // A slider moved: the setting follows at once and the frame is drawn at most once per animation
    // frame (queueDraw), with no message and nothing stored; once let go (`change`) it is kept and
    // said once. Wired once, here.
    function wireSlider(input, out, key) {
      if (!input) return;
      input.addEventListener('input', function () {
        var v = globalThis.ReviewTouch.viewLevel(Number(input.value));
        if (imgView[key] === v) return;
        imgView[key] = v;
        setText(out, signedLevel(v));
        queueDraw();
      });
      input.addEventListener('change', function () {
        saveImgView();
        say(imgLabel() + '. View only: the frame is not changed.');
      });
    }
    wireSlider(brightIn, brightOut, 'brightness');
    wireSlider(contrastIn, contrastOut, 'contrast');

    // Lets the adjusted frame go (its canvas's pixels at once, the buffers with the object).
    function dropViewCache() {
      if (viewCache && viewCache.canvas) viewCache.canvas.width = 0;
      viewCache = null;
    }

    // What the frame and the overview draw: the frame itself while the setting is neutral (mode off,
    // brightness and contrast 0; an adjusted copy of another frame is let go then), else a copy of
    // it through the tone table (ReviewTouch.viewLut). Per frame its pixels are read once (`orig`),
    // its luma histogram counted once, and one output ImageData is reused; a new setting makes the
    // 256-entry table again (into `viewTable`), runs one pass orig -> out and puts it on the
    // canvas: nothing is allocated per slider step. A next frame of the same size reuses the canvas
    // and the output (the read is the browser's new ImageData, the old one let go). The saved frame
    // never changes.
    function viewSource() {
      var img = image();
      if (!img || !img.complete || !img.naturalWidth) return null;
      var mode = imgMode(), b = imgView.brightness, k = imgView.contrast;
      if (mode === 'off' && !b && !k) {
        if (viewCache && viewCache.img !== img) dropViewCache();
        return img;
      }
      var vc = viewCache;
      if (vc && vc.img === img) {
        if (vc.bad) return img;
        if (vc.mode === mode && vc.b === b && vc.k === k) return vc.canvas;
      }
      try {
        var w = img.naturalWidth, h = img.naturalHeight, i;
        if (!vc || vc.img !== img) {
          if (!vc || vc.bad || vc.w !== w || vc.h !== h) {
            // Another size (or the first frame): a canvas and an output of this one.
            var oc = (vc && vc.canvas) || document.createElement('canvas');
            oc.width = w; oc.height = h;
            var octx = oc.getContext('2d');
            vc = viewCache = { img: null, w: w, h: h, canvas: oc, c: octx, orig: null, out: octx.createImageData(w, h), hist: viewHist, n: 1, mode: '', b: 0, k: 0, bad: false };
          }
          vc.img = img; vc.mode = ''; vc.orig = null;
          vc.c.clearRect(0, 0, w, h);
          vc.c.drawImage(img, 0, 0);
          var orig = vc.orig = vc.c.getImageData(0, 0, w, h).data;
          // Alpha (and everything) once per frame; a setting change writes RGB only.
          vc.out.data.set(orig);
          // The histogram from about 250k pixels.
          var hist = vc.hist, n = 0, step = Math.max(1, Math.floor(orig.length / 4 / 250000)) * 4;
          hist.fill(0);
          for (i = 0; i < orig.length; i += step) { hist[(orig[i] * 77 + orig[i + 1] * 150 + orig[i + 2] * 29) >> 8]++; n++; }
          vc.n = n || 1;
        }
        var lut = globalThis.ReviewTouch.viewLut(vc.hist, vc.n, mode, b, k, viewTable);
        var s = vc.orig, d = vc.out.data, len = s.length;
        for (i = 0; i < len; i += 4) { d[i] = lut[s[i]]; d[i + 1] = lut[s[i + 1]]; d[i + 2] = lut[s[i + 2]]; }
        vc.c.putImageData(vc.out, 0, 0);
        vc.mode = mode; vc.b = b; vc.k = k;
        viewGen++;
        return vc.canvas;
      } catch (e) {
        // A frame the page cannot read back: shown as it is (and not tried again on every draw).
        if (viewCache) { viewCache.img = img; viewCache.bad = true; viewCache.orig = null; }
        else viewCache = { img: img, bad: true };
        return img;
      }
    }

    return {
      brightIn: brightIn, contrastIn: contrastIn, syncSliders: syncSliders, imgLabel: imgLabel,
      cycleImg: cycleImg, setImgView: setImgView, stepBrightness: stepBrightness, stepContrast: stepContrast,
      viewSource: viewSource, viewGen: function () { return viewGen; }
    };
  }

  globalThis.ReviewView = { init: init };
})();
