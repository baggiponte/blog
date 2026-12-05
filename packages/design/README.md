# @baggiponte/design

The colours, fonts and code themes of [baggiponte.com](https://baggiponte.com): the blog, its slides and anything else that should look like them. The look is "wink refined": ivory paper, one pastel-warm accent, chunky display type, thin rules.

- `tokens.json` is the source: light and dark colours, font stacks and the Shiki themes for code.
- `tokens.css` is generated from it: the light colours and fonts on `:root`, the dark ones under `:root[data-theme="dark"]` and `:root.dark` (Slidev's dark mode).

Edit `tokens.json`, then run `node src/build.ts` (or `pnpm --filter @baggiponte/design build`) and commit both files. A unit test fails if they disagree.

In CSS: `@import "@baggiponte/design/tokens.css";`. In JavaScript: `import tokens from "@baggiponte/design/tokens.json" with { type: "json" };`.

The fonts themselves come from the Fontsource packages `@fontsource-variable/instrument-sans` and `@fontsource-variable/bricolage-grotesque`.
