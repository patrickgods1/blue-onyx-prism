// ESLint for the web UI scripts in assets/ (CI job `lint-js`; locally:
// `npm ci --ignore-scripts` once, then `node node_modules/eslint/bin/eslint.js assets`).
// Only three rules: an undefined name, an unused one and a redeclared one are bugs or dead code.
// The scripts are classic browser scripts (no modules, no build step) that talk to each other
// through the globals below; each is defined by exactly one file.
'use strict';
const globals = require('globals');

// Page globals: the file that defines each one is named beside it.
const pageGlobals = {
  PrismTime: 'readonly', // time.js
  PrismPoll: 'readonly', // live.js
  PrismMemory: 'readonly', // live.js
  PrismViewport: 'readonly', // live.js
  PrismPointer: 'readonly', // live.js
  PrismDraft: 'readonly', // live.js
  PrismTip: 'readonly', // live.js
  PrismLive: 'readonly', // live.js
  PrismDom: 'readonly', // dom.js
  PrismFetch: 'readonly', // dom.js
  PrismFmt: 'readonly', // dom.js
  PrismShell: 'readonly', // shell.js
  PrismSort: 'readonly', // sort.js
  PrismGlossary: 'readonly', // glossary.js
  PrismBench: 'readonly', // bench-core.js (charts added by bench-charts.js)
  BenchCore: 'readonly', // bench-core.js
  BenchTags: 'readonly', // bench-core.js
  BenchPoll: 'readonly', // bench-core.js
  BenchFrames: 'readonly', // bench-frames.js
  BenchShell: 'readonly', // bench-shell.js
  ClassPicker: 'readonly', // class-picker.js
  ModelPicker: 'readonly', // model-picker.js
  TrainArea: 'readonly', // train-area.js
  TrainMetrics: 'readonly', // train-metrics.js
  DatasetOpen: 'readonly', // train-dataset.js
  DatasetHeldout: 'readonly', // train-dataset.js
  RefineFloor: 'readonly', // train-refine.js
  PrismTestPage: 'readonly', // test.js
  ReviewRules: 'readonly', // review-rules.js
  ReviewTouch: 'readonly', // review-touch.js
  ReviewKeys: 'readonly', // review-keys.js
  ReviewBulk: 'readonly', // review-bulk.js
  ReviewDraft: 'readonly', // review-draft.js
  ReviewNeed: 'readonly', // review-need.js
  ReviewPace: 'readonly', // review-pace.js
  ReviewView: 'readonly', // review-view.js
  ReviewSpots: 'readonly', // review-spots.js
  ReviewPanelWidth: 'readonly', // review-panel-width.js
  ReviewFilters: 'readonly', // review-filters.js
  ReviewRescan: 'readonly', // review-rescan.js
  ReviewLock: 'readonly', // review-lock.js
};

module.exports = [
  {
    files: ['assets/**/*.js'],
    languageOptions: {
      ecmaVersion: 2020, // the newest syntax or global used: globalThis
      sourceType: 'script',
      globals: { ...globals.browser, ...pageGlobals },
    },
    linterOptions: { reportUnusedDisableDirectives: 'error' },
    rules: {
      'no-undef': 'error',
      'no-unused-vars': ['error', { caughtErrors: 'none' }],
      'no-redeclare': 'error',
    },
  },
  {
    // These two also run under node (tests require them): `module` is checked with typeof first.
    files: ['assets/class-picker.js', 'assets/model-picker.js'],
    languageOptions: { globals: { module: 'readonly' } },
  },
];
