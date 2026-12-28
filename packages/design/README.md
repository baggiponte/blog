# @baggiponte/design

The shared visual tokens of [baggianate.com](https://baggianate.com) — ivory paper, warm pastel accent, chunky display type, hairline rules — packaged with a minimal, framework-agnostic boundary so every host (`blog`, `moka`, `brag`, `expenses`, `@baggiponte/slides`) can adopt it without taking on blog-specific layout CSS or bundled font binaries.

## Package boundary

| Export                           | Purpose                                                                                                                                             | Side effects                                           |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------ |
| `@baggiponte/design/tokens.css`  | Generated CSS custom properties on `:root` and `:root[data-theme="dark"], :root.dark`                                                               | None — pure custom properties, no resets, no `@import` |
| `@baggiponte/design/tokens.json` | Machine-readable source of truth (palettes, fonts, spacing, layout, borders, radii, focus, targets, z-index, motion, Shiki themes)                  | None                                                   |
| `@baggiponte/design/base.css`    | Opt-in minimal editorial base (`box-sizing`, `html` paper/ink/font, `body` margin reset, `:focus-visible`, `::selection`, `prefers-reduced-motion`) | Global base rules only; zero blog layout classes       |
| `@baggiponte/design/fonts.css`   | Opt-in 2-line Fontsource `@import` for Instrument Sans Variable and Bricolage Grotesque Variable                                                    | Requires the optional peer packages below              |

Font binaries (`.woff2`) are never bundled inside `@baggiponte/design`. `@fontsource-variable/instrument-sans` and `@fontsource-variable/bricolage-grotesque` are declared as **optional `peerDependencies`**, so static-copy consumers stay lightweight while bundler/Slidev consumers can opt in cleanly.

## Editing tokens

Edit `tokens.json`, regenerate `tokens.css`, and commit both:

```bash
node packages/design/src/build.ts
# or
pnpm --filter @baggiponte/design build
```

`packages/design/src/css.test.ts` fails if `tokens.css` drifts from `tokens.json` or if dark mode omits any light colour.

## Adoption guides

### Astro (`blog`)

Import `tokens.css` first and let Astro's font config provide metric-matched preloaded webfonts:

```css
@import "@baggiponte/design/tokens.css";

:root {
  --sans: var(--font-sans);
  --display: var(--font-display);
}
```

### Vite / Tauri (`moka`)

Install the optional Fontsource peers alongside `@baggiponte/design`, or import `tokens.css?raw` for isolated preview frames:

```css
@import "@baggiponte/design/tokens.css";
@import "@baggiponte/design/fonts.css";
@import "@baggiponte/design/base.css";
```

### Plain static Cloudflare Workers (`brag`, `expenses`)

Copy `tokens.css` (and optionally `base.css`) into your static asset directory during build and link it directly with zero bundler required:

```bash
cp node_modules/@baggiponte/design/tokens.css public/tokens.css
cp node_modules/@baggiponte/design/base.css public/base.css
```

```html
<link rel="stylesheet" href="/tokens.css" />
<link rel="stylesheet" href="/base.css" />
```

### Slidev (`@baggiponte/slides`)

Use `@baggiponte/slides` as your Slidev theme — it loads `@baggiponte/design/tokens.css`, `@baggiponte/design/fonts.css`, and `tokens.code` (Shiki `vitesse-light` / `vitesse-dark`) automatically.

### JavaScript / TypeScript

```ts
import tokens from "@baggiponte/design/tokens.json" with { type: "json" };
```

## Versioning & release

- Pin consumers with caret ranges on the current minor (`"^0.1.0"` while pre-1.0, or `"^1.0.0"` once stabilized).
- Existing exports (`./tokens.css` and `./tokens.json`) remain pure custom properties and backwards-compatible for static-copy and `?raw` consumers.
- Publishing is automated via `.github/workflows/publish-design.yaml` using npm OIDC trusted publishing whenever `packages/design/package.json` gets a new version merged to `main`.
