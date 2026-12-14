import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { dirname } from "node:path";
import { test } from "node:test";

import tokens from "../packages/design/tokens.json" with { type: "json" };
import { site } from "../src/site.ts";
import {
  copiedTokens,
  hardWrappedLines,
  notebookBundle,
  tokenValues,
  uppercaseTitle,
  unexplainedDisables,
  type Violation,
} from "./repo-rules.ts";

const root = new URL("../", import.meta.url);
const tracked = execFileSync("git", ["ls-files"], { cwd: root, encoding: "utf8" }).split("\n").filter(Boolean);
const read = (file: string): string => readFileSync(new URL(file, root), "utf8");
const report = (violations: Violation[]): string =>
  violations.map(({ file, line, message }) => `${file}:${line} ${message}`).join("\n");

const values = tokenValues(tokens);

// The fixtures first, so each check is seen to fail on the mistake it exists for.

test("a hard-wrapped sentence is caught; lists, quotes, code and a new sentence are not", () => {
  const post = [
    "---",
    "title: x",
    "---",
    "One paragraph that goes on and",
    "on over two lines.",
    "A new paragraph.",
    "- a list item",
    "  continued",
    "```",
    "code that starts",
    "lowercase",
    "```",
    "> quoted",
  ].join("\n");
  assert.deepEqual(
    hardWrappedLines("post.md", post).map(v => v.line),
    [5],
  );
});

test("a notebook bundle has one .py, named like the export index.md points to", () => {
  const index = "---\nnotebook: model.md\n---\n";
  assert.deepEqual(notebookBundle("b", ["index.md", "model.md", "model.py"], index), []);
  assert.match(report(notebookBundle("b", ["index.md", "model.md", "model.py", "old.py"], index)), /one \.py/);
  assert.match(report(notebookBundle("b", ["index.md", "model.md"], index)), /no model\.py/);
  assert.match(report(notebookBundle("b", ["index.md", "model.py"], index)), /just marimo-export/);
  assert.match(report(notebookBundle("b", ["index.md", "x.py"], "---\ntitle: t\n---\n")), /no `notebook:`/);
});

test("a token colour or font written out is caught, in any case and short form; other colours are not", () => {
  const accent = tokens.color.light.accent;
  const css = `a { color: ${accent.toUpperCase()}; }\nb { color: #123456; font-family: "${values.fonts[0]}"; }`;
  assert.deepEqual(
    copiedTokens("x.css", css, values).map(v => v.line),
    [1, 2],
  );
  assert.equal(copiedTokens("x.css", "a { color: #fff; }", { colors: ["#ffffff"], fonts: [] }).length, 1);
  assert.equal(copiedTokens("x.css", "a { color: var(--accent); }", values).length, 0);
});

test("an oxlint-disable needs a reason after --", () => {
  assert.equal(unexplainedDisables("a.ts", "// oxlint-disable-next-line no-console").length, 1);
  assert.equal(unexplainedDisables("a.ts", "// oxlint-disable-next-line no-console --").length, 1);
  assert.equal(unexplainedDisables("a.ts", "// oxlint-disable-next-line no-console -- prints the CLI usage").length, 0);
});

// Then the repository itself.

const posts = tracked.filter(file => /^content\/blog\/[^/]+\/index\.md$/.test(file));

test("posts are written one paragraph per line", () => {
  assert.equal(report(posts.flatMap(file => hardWrappedLines(file, read(file)))), "");
});

test("every bundle with a notebook has exactly one, and its export", () => {
  const violations = posts.flatMap(file => {
    const dir = dirname(file);
    return notebookBundle(dir, readdirSync(new URL(`${dir}/`, root)), read(file));
  });
  assert.equal(report(violations), "");
});

// Config files that have to spell a family out because they can't read the tokens: Astro's font loader and
// Slidev's theme defaults, both naming the Fontsource package's family.
const spellsFonts = new Set(["astro.config.ts", "packages/slides/package.json"]);
const styled = tracked.filter(
  file =>
    /\.(css|ts|astro|js|mjs|json|vue)$/.test(file) &&
    /^(src|packages|workers|scripts)\/|^astro\.config\.ts$/.test(file) &&
    !file.startsWith("packages/design/") &&
    !file.endsWith(".test.ts") &&
    file !== "scripts/repo-rules.ts",
);

test("colours and fonts come from @baggiponte/design, never copied", () => {
  const violations = styled.flatMap(file =>
    copiedTokens(file, read(file), spellsFonts.has(file) ? { ...values, fonts: [] } : values),
  );
  assert.equal(report(violations), "");
});

test("every oxlint-disable says why", () => {
  // The rule's own files quote the directive as examples.
  const code = tracked.filter(file => /\.(ts|astro|js|mjs)$/.test(file) && !file.startsWith("scripts/repo-rules."));
  assert.equal(report(code.flatMap(file => unexplainedDisables(file, read(file)))), "");
});

// Posts' titles are checked by their schema (src/lib/post-schema.ts), talks' by theirs (src/talks/data.ts).
test("the site's own name and title are lowercase", () => {
  const violations = [...uppercaseTitle("src/site.ts", site.title), ...uppercaseTitle("src/site.ts", site.name)];
  assert.equal(report(violations), "");
});
