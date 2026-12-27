import assert from "node:assert/strict";
import { test } from "node:test";

import { destination } from "./index.ts";

const from = (url: string): string => destination(new URL(url));

test("talks keep their path and query under /talks", () => {
  assert.equal(from("https://talks.baggiponte.com/"), "https://baggianate.com/talks/");
  assert.equal(
    from("https://talks.baggiponte.com/pbg-polars/12?clicks=1"),
    "https://baggianate.com/talks/pbg-polars/12?clicks=1",
  );
});

test("the tools subdomain opens the formatter", () => {
  assert.equal(from("https://tools.baggiponte.com/"), "https://baggianate.com/tools/formatter/");
});

test("tools still on the blog keep their path under /tools", () => {
  assert.equal(from("https://tools.baggiponte.com/preferiresti/"), "https://baggianate.com/tools/preferiresti/");
  assert.equal(from("https://tools.baggiponte.com/formatter"), "https://baggianate.com/tools/formatter");
});

test("dropped tools land on the tools index", () => {
  assert.equal(from("https://tools.baggiponte.com/metronomo/"), "https://baggianate.com/tools/");
  assert.equal(from("https://tools.baggiponte.com/accordatore/?x=1"), "https://baggianate.com/tools/");
});
