---
theme: ..
layout: cover
title: the slides theme
author: luca baggi
event: pycon italia
date: may 2027
---

# the slides theme

one token package, shared across posts, tools and talks

::aside::

<div class="qr">qr code here</div>

<style>
.qr {
  width: 140px;
  height: 140px;
  display: grid;
  place-items: center;
  border: var(--border-width) dashed var(--rule);
  border-radius: var(--radius-md);
  font: 12px var(--mono);
  color: var(--muted);
}
</style>

---

# what you get

the blog's editorial look adapted for a 16:9 projector

- ivory paper and warm accent in both light and dark modes
- Bricolage Grotesque headings paired with Instrument Sans body text
- <mark>highlighted words</mark> and `inline code` from `@baggiponte/design`
- [links](https://baggianate.com) underlined in the accent colour

> one source of truth in `tokens.json` keeps talks and articles aligned.

---
layout: code
---

# syntax highlighting from tokens.json

```ts [setup/shiki.ts]{1,4}
import tokens from "@baggiponte/design/tokens.json" with { type: "json" };

export default () => ({
  themes: tokens.code,
});
```

---
layout: quote
author: luca baggi
source: baggianate.com design system
---

Keep the shared token package tiny and semantic; let each host adapt layout and density to its own medium.

---

# tables & token-driven charts

surfaces, rules and SVG marks follow light and dark tokens automatically

<div class="slide-data-grid">

| surface | light | dark |
| --- | --- | --- |
| paper | `--paper` | `--paper` |
| ink | `--ink` | `--ink` |
| accent | `--accent` | `--accent` |
| ok | `--ok` | `--ok` |

<figure class="slide-chart">
  <svg viewBox="0 0 430 210" role="img" aria-label="WCAG contrast ratios by token pair">
    <line class="chart-grid" x1="108" y1="20" x2="108" y2="170" />
    <line class="chart-grid" x1="178" y1="20" x2="178" y2="170" />
    <line class="chart-grid" x1="248" y1="20" x2="248" y2="170" />
    <line class="chart-grid" x1="318" y1="20" x2="318" y2="170" />
    <line class="chart-axis" x1="108" y1="20" x2="108" y2="170" />
    <line class="chart-axis" x1="108" y1="170" x2="408" y2="170" />
    <text class="chart-label" x="100" y="50" text-anchor="end">ink / paper</text>
    <rect class="chart-bar" x="108" y="34" width="231" height="24" rx="6" />
    <text class="chart-value" x="347" y="50">16.5:1</text>
    <text class="chart-label" x="100" y="98" text-anchor="end">dark cta</text>
    <rect class="chart-bar--ok" x="108" y="82" width="105" height="24" rx="6" />
    <text class="chart-value" x="221" y="98">7.49:1</text>
    <text class="chart-label" x="100" y="146" text-anchor="end">muted</text>
    <rect class="chart-bar--accent" x="108" y="130" width="76" height="24" rx="6" />
    <text class="chart-value" x="192" y="146">5.44:1</text>
    <text class="chart-label" x="108" y="192" text-anchor="middle">0</text>
    <text class="chart-label" x="178" y="192" text-anchor="middle">5:1</text>
    <text class="chart-label" x="248" y="192" text-anchor="middle">10:1</text>
    <text class="chart-label" x="318" y="192" text-anchor="middle">15:1</text>
  </svg>
  <figcaption>svg marks read --muted, --ok and --accent with zero hardcoded hexes</figcaption>
</figure>

</div>

---
layout: section
kicker: next up
---

# ready for the stage
