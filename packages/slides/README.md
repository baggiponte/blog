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
