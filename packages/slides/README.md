# @baggiponte/slides

Official Slidev theme adapter for [baggianate.com](https://baggianate.com), consuming `@baggiponte/design` as its single source of truth for colours, fonts, radii, borders, focus/motion tokens, and Shiki syntax themes (`vitesse-light` / `vitesse-dark`).

The theme is completely decoupled from the blog's Astro app (zero imports outside `packages/slides/`) and supports both light and dark modes (`colorSchema: "both"`).

## Usage

In a new deck inside this repo, start with `just talk <slug>` or point frontmatter at the workspace theme:

```markdown
---
theme: ../../packages/slides
layout: cover
title: my talk
author: luca baggi
event: pycon italia
date: may 2027
---

# my talk

a short subtitle
```

Author resolution checks slide frontmatter `author` (on `cover`), then Slidev's `author` / `themeConfig.author`, falling back to `luca baggi`. Set `footer: false` on any slide to hide the bottom brand and page number.

## Layouts

- **`cover`**: kicker (`event`, `date`), display title, byline (`author`), and optional `::aside::` slot for QR codes or logos.
- **`default`**: standard editorial content slide with lists, `<mark>`, inline code, links, blockquotes, tables, and charts.
- **`code`**: compact heading paired with a large syntax-highlighted code tile (`setup/shiki.ts` reads `tokens.code`).
- **`quote`**: centered editorial pull-quote with `--accent` left rule and optional `author` / `source` frontmatter attribution.
- **`section`**: full-slide section break with optional `kicker`.

## Tables & token-driven charts

Markdown tables receive editorial borders, `--code-bg` surfaces, and `tabular-nums` automatically.

For inline SVG charts that follow light and dark modes with zero hardcoded hexes, use `.slide-chart` (and optionally `.slide-data-grid` for side-by-side table + chart layouts) with the theme's semantic SVG classes:

- `.chart-axis` (`--rule`) and `.chart-grid` (`--line`)
- `.chart-bar` (`--muted`), `.chart-bar--accent` (`--accent`), `.chart-bar--ok` (`--ok`)
- `.chart-label` (`--muted`, `--mono`) and `.chart-value` (`--ink`, `--mono`)

## Local development

```bash
pnpm dev:slides-theme    # live preview of packages/slides/example/slides.md
pnpm build:slides-theme  # production build of the example deck
```

## External reuse & publishing

### Current boundary

`@baggiponte/slides` is currently marked `"private": true` in this monorepo, depends on `"@baggiponte/design": "workspace:*"`, and is consumed directly by internal decks (`just talk <slug>` via `theme: ../../packages/slides`).

### Reusing outside this repo today (without publishing)

**Option A — Local tarballs** (works with any external Slidev project using `@slidev/cli >= 53.0.0`):

```bash
pnpm --filter @baggiponte/design pack --pack-destination /tmp/baggiponte-pack
pnpm --filter @baggiponte/slides pack --pack-destination /tmp/baggiponte-pack
```

`packages/slides/package.json` declares `"files": ["layouts", "setup", "styles", "slide-bottom.vue", "README.md"]`, so packing ships only the theme surface (excluding `example/`) and `pnpm pack` rewrites `"@baggiponte/design": "workspace:*"` to the current workspace version of `@baggiponte/design`.

In the external project, install both tarballs alongside `@slidev/cli`, and override `@baggiponte/design` to the local tarball whenever that version is not yet published on npm (for pnpm, add `overrides: { "@baggiponte/design": "file:..." }` in `pnpm-workspace.yaml`; for npm, add `"overrides"` in `package.json`). Note that `@baggiponte/slides` declares `@fontsource-variable/bricolage-grotesque` and `@fontsource-variable/instrument-sans` as runtime dependencies, so installing it requires npm registry access or a warm local package cache for those Fontsource packages plus `@slidev/cli`. Then set `theme: "@baggiponte/slides"` in slide frontmatter.

**Option B — Local checkout / path**: point a deck's frontmatter directly at a local checkout (`theme: ../path/to/blog/packages/slides`) with `@baggiponte/design` and the two Fontsource packages installed in the host project.

### Publishing later as an npm Slidev theme

To publish `@baggiponte/slides` as a standalone registry theme later:

1. Publish the matching `@baggiponte/design` version to npm first so the rewritten dependency resolves from the registry without overrides.
2. Remove `"private": true` from `packages/slides/package.json` (and bump `"version"` as needed).
3. Keep `"files"` scoped to `layouts`, `setup`, `styles`, `slide-bottom.vue`, and `README.md` (excluding `example/`).
4. In external decks, install `@baggiponte/slides` from npm and set `theme: "@baggiponte/slides"` in frontmatter.
