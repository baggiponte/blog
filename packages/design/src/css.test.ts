import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

import manifest from "../package.json" with { type: "json" };
import tokens from "../tokens.json" with { type: "json" };
import { tokensCss } from "./css.ts";

function parseHexRgb(hex: string): [number, number, number] {
  const match = /^#([0-9a-f]{6})$/i.exec(hex);
  assert.ok(match !== null, `expected 6-digit hex colour, got ${hex}`);
  const value = Number.parseInt(match[1] ?? "", 16);
  return [(value >> 16) & 0xff, (value >> 8) & 0xff, value & 0xff];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = parseHexRgb(hex).map(channel => {
    const srgb = channel / 255;
    return srgb <= 0.03928 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * (r ?? 0) + 0.7152 * (g ?? 0) + 0.0722 * (b ?? 0);
}

function contrastRatio(foreground: string, background: string): number {
  const l1 = relativeLuminance(foreground);
  const l2 = relativeLuminance(background);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

test("tokens.css is up to date with tokens.json", async () => {
  const committed = await readFile(new URL("../tokens.css", import.meta.url), "utf8");
  assert.equal(committed, tokensCss(tokens), "run `node packages/design/src/build.ts` and commit tokens.css");
});

test("tokens.css contains pure custom properties without resets or font imports", async () => {
  const committed = await readFile(new URL("../tokens.css", import.meta.url), "utf8");
  assert.doesNotMatch(committed, /@import\b/);
  assert.doesNotMatch(committed, /\bbox-sizing\b/);
});

test("base.css uses only design tokens and carries no blog layout selectors", async () => {
  const base = await readFile(new URL("../base.css", import.meta.url), "utf8");
  const stripped = base.replace(/\/\*[\s\S]*?\*\//g, "");

  assert.doesNotMatch(stripped, /#[0-9a-fA-F]{3,8}\b|\b(?:rgba?|hsla?)\s*\(/);
  for (const match of stripped.matchAll(/\bfont-family\s*:\s*([^;}]+)/gi)) {
    assert.match((match[1] ?? "").trim(), /^var\(--/);
  }
  assert.doesNotMatch(stripped, /\.(?:wrap|post|prose|streams|bar|tab|brand|search|foot)\b/);

  assert.match(stripped, /box-sizing:\s*border-box/);
  assert.match(stripped, /background:\s*var\(--paper\)/);
  assert.match(stripped, /color:\s*var\(--ink\)/);
  assert.match(stripped, /font-family:\s*var\(--sans\)/);
  assert.match(
    stripped,
    /:focus-visible\s*\{[\s\S]*var\(--focus-width\)[\s\S]*var\(--accent\)[\s\S]*var\(--focus-offset\)/,
  );
  assert.match(stripped, /::selection\s*\{[\s\S]*var\(--mark\)/);
  assert.match(stripped, /@media\s*\(prefers-reduced-motion:\s*reduce\)/);
});

test("fonts.css imports only optional peer Fontsource packages declared in package.json", async () => {
  const fonts = await readFile(new URL("../fonts.css", import.meta.url), "utf8");
  const imports = [...fonts.matchAll(/@import\s+"([^"]+)";/g)].map(match => match[1] ?? "");
  const declaredPeers = new Set(Object.keys(manifest.peerDependencies));
  const optionalPeers = Object.entries(manifest.peerDependenciesMeta)
    .filter(([pkg, meta]) => declaredPeers.has(pkg) && meta.optional)
    .map(([pkg]) => pkg);

  assert.equal(imports.length, 2);
  assert.deepEqual(imports.toSorted(), optionalPeers.toSorted());
});

test("WCAG 2.1 contrast ratios for --on-accent in dark mode and light CTA candidate", () => {
  const darkOnAccent = contrastRatio(tokens.color.dark["on-accent"], tokens.color.dark.accent);
  assert.ok(darkOnAccent >= 7.0, `dark --on-accent should pass AAA (>= 7.0), got ${darkOnAccent.toFixed(2)}`);
  assert.equal(darkOnAccent.toFixed(2), "7.49");

  const currentLightOnAccent = contrastRatio(tokens.color.light["on-accent"], tokens.color.light.accent);
  assert.equal(currentLightOnAccent.toFixed(2), "3.73");

  const inkOnLightAccent = contrastRatio(tokens.color.light.ink, tokens.color.light.accent);
  assert.ok(
    inkOnLightAccent >= 4.5,
    `light --ink on --accent should pass AA (>= 4.5), got ${inkOnLightAccent.toFixed(2)}`,
  );
  assert.equal(inkOnLightAccent.toFixed(2), "4.59");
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
