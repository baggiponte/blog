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
});
