# Writing the docs

How the documentation of Blue Onyx Prism is organised and written. Read this before you add or
change a page, whether you are a person or an AI agent: the same pages serve both, so they have to
be easy to follow and exact enough to act on.

## Quick path

1. Find the kind of page your change belongs to (below), and the page itself in the
   [docs index](README.md).
2. Write it to the page template, in the voice described under [Voice](#voice).
3. If you add a config key or a route, add its row in the format under
   [Formats tests parse](#formats-tests-parse).
4. If you move or rename a heading or a source file, keep everything that names it working: run
   `python3 -I scripts/docs/check_refs.py --check` (CI runs it too).

## Where each kind of fact goes

The docs follow four kinds of page. Put a fact in the one place it belongs and link to it from
elsewhere; never keep two copies that can drift apart.

| Kind | Folder | Holds | Example |
|---|---|---|---|
| How-to guide | `docs/guides/`, `docs/training/` | What a reader does and why, step by step, with the settings that matter for the task | Installing, connecting Blue Iris, training a model |
| Reference | `docs/reference/` | Complete, exact lists: every key, route, command, metric, file format, term | `config.md`, `http-api.md` |
| Explanation | `docs/ARCHITECTURE.md` (and `docs/DEVELOPMENT.md` for building and testing) | How the parts fit, the rules that keep them correct, and why it was built this way | The request path, the design decisions |
| Evidence | `docs/research/` | Measurements and studies, each dated, with its hardware, version and method | Auto-label tier measurements |

Two more folders hold what is not maintained as current documentation:

- `docs/history/`: plans and audit records, kept as they were written. Other files cite their
  finding IDs (`RR-*`, `RA-*`). Do not rewrite them; a new audit appends its findings and
  measurements to `history/PRODUCTION_REVIEW.md`, and a fact that readers need today goes into a
  current page as well.
- `docs/images/`: screenshots and charts. Charts are generated (`scripts/docs/gen_readme_charts.py`).

`README.md` at the root is the front page: what the project is, how to start, and where to read
on. It links into the docs rather than repeating them.

## Page template

Every page in `guides/`, `training/` and `reference/` starts the same way, so a reader (or an
agent) can tell within a few lines whether it is the right page:

1. **Title**, a plain noun phrase ("Footage import", not "Importing your footage like a pro").
2. **One to three sentences**: what the page covers and who it is for.
3. **Quick path** (guides): the few steps most readers need, each linking to its section below.
4. **Task sections**, in the order a reader meets them.
5. **Reference**: tables at the end of the page, or a link to the row in `docs/reference/`.
6. **Measured**: a one-line conclusion with its key number and a link to the `docs/research/`
   page that holds the method and the full table.
7. **Related**: links to the pages a reader goes to next.

Reference pages skip the quick path and say how the page is ordered instead.

## Voice

- Plain declarative sentences, second person ("you"), present tense.
- Say what happens, then the condition: "A frame is dropped when the queue is full", not "In the
  event that the queue becomes full, frames may potentially be dropped".
- Specific over general: a number with its unit, a key with its default, a command you can paste.
  A number that was measured links to where it was measured.
- One term per idea, the word the pages use. The glossary
  ([`reference/glossary.md`](reference/glossary.md)) is generated from `assets/glossary.js`, the
  text the pages' `?` buttons show; use its words.
- No marketing words (powerful, seamless, robust, blazing, effortless, cutting-edge), no emoji in
  headings, no exclamation marks.
- No history in a how-to: "was changed in 0.3.0", "phase 5 of the plan" and "earlier versions did"
  belong in `CHANGELOG.md` or `docs/history/`, unless the reader must act on it (an upgrade step).
- A rule names the code that enforces it, in backticks (`labels::update`, `fsx::write_atomic`), so
  a reader can find it and an agent can check it.
- UI labels in *italics* as the page shows them (*Save models*); buttons that act in **bold** where
  the page does.

## Layout rules

- Wrap prose at 110 characters. **Tables and code blocks are exempt**: a table row stays on one
  line, because tests parse some tables row by row and Markdown cannot wrap a row.
- Keys, file names, paths, commands, routes and code names in backticks.
- Headings are stable anchors. Other files link to them and code points at them by name, so treat
  a heading rename like an API change: run `check_refs.py --check` and fix what it reports.
- Diagrams are Mermaid, so GitHub draws them in both themes:
  - start each with `accTitle:` and `accDescr:` lines (screen readers read them);
  - use no hard-coded colours (the dark theme recolours the defaults);
  - put a one-line prose summary right before the diagram: offline copies show Mermaid as text.
- Images: PNG screenshots in `docs/images/screenshots/` as `<name>-light.png` / `<name>-dark.png`,
  shown through `<picture>` so the reader's theme picks one, each with alt text that says what it
  shows. Keep each under 400 KB. Screenshots show public demo data only (the pinned MEVA clips and
  the public benchmark sets): never a private model name, a camera frame of yours, a host name or a
  local path.
- Charts: edit `docs/images/charts/data.json`, then run `python3 -I scripts/docs/gen_readme_charts.py`
  (CI runs it with `--check`). Every chart names its source page, device, image set, version and
  date; a chart compares models or devices on one machine, never machines with each other. The
  chart's full table lives in that source page, and the alt text carries the key numbers.

## Section pointers

Code comments, scripts and messages point at a section by the file and the heading's text:

```text
docs/guides/install.md "Running as a service"
docs/training/review.md, "Spots"
```

The quoted text matches a heading or a bold lead (`**Lead.**` at the start of a line or list item)
of that file: exactly, or the heading cut before its first parenthesis, ignoring case. So
`"Closer look at loose labels"` matches the heading `Closer look at loose labels (tighten)`. Do
not point at a word in the middle of a paragraph: it cannot be checked.

`scripts/docs/check_refs.py --check` finds every pointer and every relative Markdown link and
anchor in the tracked files and fails on one that does not resolve. Pointers inside code blocks
count too (a command's comment can point at a section); a block fenced as ```` ```text ```` holds
examples and is skipped. Released `CHANGELOG.md`
entries are skipped: they are history, and the forwarding pages below keep them meaningful.

## Source paths

The same command checks that every source file a doc or a comment names is a file `git ls-files` lists, by
exact case. A new file counts once it is staged (`git add`).

```text
src/server/network.rs      a full path, or a folder: src/server/
`server/network.rs`        a short name: the end of a tracked path, cut at a /
`network.rs:123`           with a line number, which is not checked
`assets/bench-*.js`        a pattern: at least one tracked file
`js_{bulk,pace}.rs`        each part: at least one tracked file
`templates/<step>.html`    a placeholder stands for any text
```

- A full path starts with `src/`, `tests/`, `scripts/`, `assets/`, `templates/`, `packaging/`, `deploy/` or
  `.github/`. It is checked wherever it stands, in code, scripts and workflows too, also after `../` or a
  variable for the repository's root (`$ROOT`, `$REPO`, `$GITHUB_WORKSPACE`, `$(var.RepoRoot)`). After another
  folder or variable (`/opt/x/scripts/`, `$OPT/scripts/`) it is not.
- A name such as `tests/transcript.rs` is also right as the end of a tracked path, except in a link and after
  `../` or a root variable.
- In Markdown a short name counts everywhere, for HTML, YAML, TOML and WiX files only in backticks.
- In the comments of other files a short name counts for Rust, JavaScript, CSS and PowerShell files, and in
  backticks for HTML files. Short Python, shell, YAML, TOML and WiX names there are not checked. In a block
  comment, a line without a comment mark of its own is read for short names only in CSS and WiX files.
- `--check` cannot see a short name that is wrong but still fits some tracked file: a moved `plan.rs` while
  another `plan.rs` exists, or a file that kept its name but left the folder the sentence says it is in.
- `--apply` rewrites only what git no longer lists. It prints every other line that holds the base name of
  a moved file, whatever stands around it (`/opt/x/scripts/a.sh`, `/static/a.js`, code), or a moved folder's
  name with a `/`, or a pattern that fits one; only another tracked file's full path is left out. Look at each
  line. Read the diff too: a path that means the installed program folder is rewritten as well.
- A short folder name (`cache/`) is not checked, because it may be a folder of the data root. Write
  `src/collect/labels/` when you mean the source.
- When a file is gone on purpose, reword the sentence so that it does not name it.
- A right name that is no tracked file (written by a build, a user's own file, another project's source) goes
  in `PATH_EXCEPTIONS` in the script, with its reason. An entry that nothing needs any more is an error.
- Not checked: `docs/history/`, released `CHANGELOG.md` entries, `tests/data/`, ```` ```text ```` blocks,
  `.gitignore`, `.dockerignore`, `scripts/docs/check_refs.py` and `pin_readme.py`, paths with a leading `/`,
  Rust module paths (`labels::update`), short names with another ending (`.yaml`, `.json`, `.wxl`, `.service`), and
  other relative names (`../x.sh`): write those from the root.

## Formats tests parse

Some tests read the docs, so these formats are fixed:

- **Config keys** (`docs/reference/config.md`; tests in `src/config/tests.rs`, `src/collect/config/tests.rs`,
  `src/training/config/tests.rs`): one table row per key, starting `` | `key` | `` with the key's full
  name (`` | `collect.max_gb` | ``), its default, then its meaning, range and when a change
  applies. The `collect` section also needs its own `` | `collect` | `` row and every bucket name
  in backticks. A key without a row fails the build's tests.
- **Routes** (`docs/reference/http-api.md`; test in `src/server/tests.rs`): one `## Routes` section; in
  it, one table whose second column names each path in backticks, query and `[...]` parts allowed
  after it (`` `/v1/review/next?bucket=` ``). Every routed path needs a row, and every row's path
  must be routed.
- **Commands** (`docs/reference/cli.md`; test `cli_reference_matches_the_docs` in `src/cli/tests.rs`):
  the part between `<!-- cli:begin -->` and `<!-- cli:end -->` is generated from the program's
  own help; never edit it by hand. After a change to a command, an option or its `///` comment,
  run `BOP_UPDATE_DOCS=1 cargo test --lib cli_reference`.
- **Glossary** (`docs/reference/glossary.md`): generated; run
  `node scripts/docs/gen_glossary.mjs` after editing `assets/glossary.js`. A test fails when the
  page and the script disagree.
- **Install commands** (`docs/guides/install.md`; `packaging/release/archive-smoke-test.sh`, run by
  `packaging.yml` and `release.yml`): the first `sh` block under "Linux service (systemd)" and under "macOS
  service (launchd)" is the one that installs the archive, with exactly one line that starts with `V=`, the
  version. CI puts its own version there and runs the rest as written, so keep both headings and put no other
  `sh` block before it. The commands joined with `&&` are the last thing in the block: it runs without `-e`,
  so a command after them would hide that one of them failed.

## Moving a section

1. Move the text, then leave the old heading in place with one line that links to the new home,
   so old links and anchors still land somewhere useful.
2. Update pointers: `check_refs.py --apply <map.json>` rewrites pointers and links from a list of
   `{"from", "section", "to", "to_section"}` entries; `--check` then must pass. For a moved source file or
   folder the entry is `{"from": "<old path>", "to": "<new path>"}`. A split file gets
   one entry, to the file that keeps the main part. Run it after the move is staged (`git mv`). It does not
   edit patterns or rewrap lines; see [Source paths](#source-paths) for what to look at afterwards.
3. Files that ship outside GitHub (installers, archives, the Windows data-folder script) or that
   were published (release notes) may still name the old place. These anchors are permanent and
   must keep resolving:
   - `README.md#upgrading-from-020-or-earlier` (linked from `scripts/data_folder.ps1`, which
     installed MSIs run);
   - every heading under the README's "Moved sections" (old README anchors that released text and
     release notes link to; each holds a one-line link to the section's new home);
   - every heading of a forwarding page (`docs/TRAINING.md`, `docs/DATASET.md` and the other
     files left at an old path);
   - `docs/RELEASE_CHECKLIST.md#verifying-a-download-for-users-link-it-from-the-release-notes`.

## Related

- [Docs index](README.md)
- [`CLAUDE.md`](../CLAUDE.md): the map AI agents start from
- [ARCHITECTURE.md](ARCHITECTURE.md): the explanation pages' home; a change to a flow, a rule or a design decision
  updates it in the same pull request
