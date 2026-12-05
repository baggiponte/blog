import assert from "node:assert/strict";
import { test } from "node:test";

import { destination } from "./index.ts";

const from = (url: string): string => destination(new URL(url));

test("talks keep their path and query under /talks", () => {
  assert.equal(from("https://talks.baggiponte.com/"), "https://baggiponte.com/talks/");
  assert.equal(
    from("https://talks.baggiponte.com/pbg-polars/12?clicks=1"),
    "https://baggiponte.com/talks/pbg-polars/12?clicks=1",
  );
});

test("the tools subdomain opens the formatter", () => {
  assert.equal(from("https://tools.baggiponte.com/"), "https://baggiponte.com/tools/formatter/");
});

test("tools still on the blog keep their path under /tools", () => {
  assert.equal(from("https://tools.baggiponte.com/preferiresti/"), "https://baggiponte.com/tools/preferiresti/");
  assert.equal(from("https://tools.baggiponte.com/formatter"), "https://baggiponte.com/tools/formatter");
});

test("dropped tools land on the tools index", () => {
  assert.equal(from("https://tools.baggiponte.com/metronomo/"), "https://baggiponte.com/tools/");
  assert.equal(from("https://tools.baggiponte.com/accordatore/?x=1"), "https://baggiponte.com/tools/");
});
