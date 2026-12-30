// Generates docs/reference/glossary.md from assets/glossary.js (the text the pages' `?` buttons
// show). `node scripts/docs/gen_glossary.mjs` writes the page; `--check` compares it with the
// file on disk and exits 1 when they differ. Plain Node ESM, no dependencies.
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

const root = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const source = readFileSync(join(root, "assets", "glossary.js"), "utf8");
const target = join(root, "docs", "reference", "glossary.md");

// Evaluate the script the way a browser does: it assigns PrismGlossary to the global object.
const context = vm.createContext({});
context.globalThis = context;
vm.runInContext(source, context);
const TERMS = context.PrismGlossary.TERMS;

// A group is a `//` line of at most 4 words directly followed by a key line, inside TERMS.
const keyLine = /^\s+([A-Za-z0-9_]+):\s*"/;
const groups = new Map();
let group = null;
let inTerms = false;
const lines = source.split("\n");
for (let i = 0; i < lines.length; i++) {
  const line = lines[i];
  if (/\bvar TERMS = \{/.test(line)) {
    inTerms = true;
    continue;
  }
  if (!inTerms) continue;
  if (/^\s*\};?\s*$/.test(line)) break;
  const comment = /^\s+\/\/\s*(.+?)\s*$/.exec(line);
  if (comment && comment[1].split(/\s+/).length <= 4 && keyLine.test(lines[i + 1] ?? "")) {
    group = comment[1];
    continue;
  }
  const key = keyLine.exec(line);
  if (key) {
    if (group === null) throw new Error(`glossary key ${key[1]} comes before any group title`);
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(key[1]);
  }
}

const listed = [...groups.values()].flat();
const missing = Object.keys(TERMS).filter((k) => !listed.includes(k));
if (missing.length) throw new Error(`terms not found under a group in glossary.js: ${missing}`);

const cell = (text) => text.replace(/\|/g, "\\|").replace(/\s+/g, " ").trim();
let out = `# Glossary

The terms the web pages explain behind their \`?\` buttons, one sentence each. Generated from
\`assets/glossary.js\` by \`node scripts/docs/gen_glossary.mjs\`; edit that file, not this page.
`;
for (const [title, keys] of groups) {
  out += `\n## ${title}\n\n| Term | Meaning |\n|---|---|\n`;
  for (const key of keys) out += `| \`${key}\` | ${cell(TERMS[key])} |\n`;
}

if (process.argv.includes("--check")) {
  let current = null;
  try {
    current = readFileSync(target, "utf8").replace(/\r\n/g, "\n");
  } catch {
    // missing: reported below
  }
  if (current !== out) {
    console.error(
      "docs/reference/glossary.md is out of date: run `node scripts/docs/gen_glossary.mjs`"
    );
    process.exit(1);
  }
} else {
  writeFileSync(target, out);
}
