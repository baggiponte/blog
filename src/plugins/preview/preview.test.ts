import assert from "node:assert/strict";
import { test } from "node:test";

import tokens from "@baggiponte/design/tokens.json" with { type: "json" };
import sharp from "sharp";

import { displayFonts, height, renderPreview, titleSize, width } from "./preview.ts";

test("longer titles get smaller type", () => {
  assert.ok(titleSize("how i use agents") > titleSize("how i use agents, november 2026, with a much longer subtitle"));
});

const hex = (r: number, g: number, b: number): string =>
  `#${[r, g, b].map(channel => channel.toString(16).padStart(2, "0")).join("")}`;

test("the preview is a card-sized PNG on paper, with ink for the title and the accent for its dot", async () => {
  const palette = tokens.color.light;
  const png = await renderPreview("how i use agents, november 2026", palette, await displayFonts());
  const { data, info } = await sharp(png).removeAlpha().raw().toBuffer({ resolveWithObject: true });
  assert.deepEqual([info.width, info.height], [width, height]);
  const colours = new Set<string>();
  for (let i = 0; i < data.length; i += 3) {
    colours.add(hex(data[i] ?? 0, data[i + 1] ?? 0, data[i + 2] ?? 0));
  }
  assert.equal(hex(data[0] ?? 0, data[1] ?? 0, data[2] ?? 0), palette.paper);
  assert.ok(colours.has(palette.ink), "no ink-coloured pixels: the title is missing");
  assert.ok(colours.has(palette.accent), "no accent-coloured pixels: the dot is missing");
});
