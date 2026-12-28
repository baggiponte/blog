import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

import tokens from "../tokens.json" with { type: "json" };
import { tokensCss } from "./css.ts";

test("tokens.css is up to date with tokens.json", async () => {
  const committed = await readFile(new URL("../tokens.css", import.meta.url), "utf8");
  assert.equal(committed, tokensCss(tokens), "run `node packages/design/src/build.ts` and commit tokens.css");
});

test("dark mode overrides every light colour, so no colour stays light in the dark", () => {
  assert.deepEqual(Object.keys(tokens.color.dark).toSorted(), Object.keys(tokens.color.light).toSorted());
});

test("the dark colours apply both to the blog's data-theme and to Slidev's dark class", () => {
  const css = tokensCss(tokens);
  const dark = css.slice(css.indexOf(":root[data-theme"));
  assert.match(dark, /:root\.dark \{/);
  assert.match(dark, new RegExp(`--paper: ${tokens.color.dark.paper};`));
  assert.match(dark, new RegExp(`--on-accent: ${tokens.color.dark["on-accent"]};`));
  assert.match(dark, new RegExp(`--ok: ${tokens.color.dark.ok};`));
  assert.match(dark, new RegExp(`--danger: ${tokens.color.dark.danger};`));
});

test("non-themed scale tokens are emitted on :root with expected prefixes", () => {
  const css = tokensCss(tokens);
  const rootLines = new Set(
    css
      .slice(0, css.indexOf(":root[data-theme"))
      .split("\n")
      .map(line => line.trim()),
  );

  for (const [step, value] of Object.entries(tokens.space)) {
    assert.ok(rootLines.has(`--space-${step}: ${value};`), `missing --space-${step}`);
  }
  for (const [name, value] of Object.entries(tokens.layout)) {
    assert.ok(rootLines.has(`--${name}: ${value};`), `missing --${name}`);
  }
  for (const [name, value] of Object.entries(tokens.border)) {
    assert.ok(rootLines.has(`--border-${name}: ${value};`), `missing --border-${name}`);
  }
  for (const [name, value] of Object.entries(tokens.radius)) {
    assert.ok(rootLines.has(`--radius-${name}: ${value};`), `missing --radius-${name}`);
  }
  for (const [name, value] of Object.entries(tokens.focus)) {
    assert.ok(rootLines.has(`--focus-${name}: ${value};`), `missing --focus-${name}`);
  }
  for (const [name, value] of Object.entries(tokens.target)) {
    assert.ok(rootLines.has(`--target-${name}: ${value};`), `missing --target-${name}`);
  }
  for (const [name, value] of Object.entries(tokens.z)) {
    assert.ok(rootLines.has(`--z-${name}: ${value};`), `missing --z-${name}`);
  }
  for (const [name, value] of Object.entries(tokens.motion)) {
    assert.ok(rootLines.has(`--${name}: ${value};`), `missing --${name}`);
  }
});
