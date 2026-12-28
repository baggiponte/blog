# design system

The visual language of `baggianate.com` lives in `packages/design/tokens.json` (`@baggiponte/design`), which generates `packages/design/tokens.css` via `node packages/design/src/build.ts`. All site stylesheets (`src/styles/`, `src/plugins/`) and the Slidev theme (`packages/slides/`) consume those custom properties rather than hard-coding colours or font stacks.

## Package Boundary & Adapters

`@baggiponte/design` stays minimal and framework-agnostic while each host keeps its own layout and density adapter:

- **`@baggiponte/design`** (`packages/design/`):
  - `./tokens.css` — pure CSS custom properties on `:root` and `:root[data-theme="dark"], :root.dark` (no resets, no `@import`).
  - `./tokens.json` — structured source for build tools, Shiki themes, OG image renderers, and chart config.
  - `./base.css` — opt-in minimal editorial base (`box-sizing`, paper/ink/font, `body` margin, `:focus-visible`, `::selection`, `prefers-reduced-motion`).
  - `./fonts.css` — opt-in Fontsource imports backed by optional `peerDependencies` (zero `.woff2` binaries bundled into `@baggiponte/design`).
- **Host adapters**:
  - **`blog` (Astro)**: imports `@baggiponte/design/tokens.css` and maps `--sans` / `--display` to Astro's preloaded, metric-matched webfont variables.
  - **`moka` (Vite / Tauri)**: imports `tokens.css`, `fonts.css`, and `base.css` (or `tokens.css?raw` for isolated previews).
  - **`brag` & `expenses` (plain static Cloudflare Workers)**: copy `tokens.css` (and optionally `base.css`) into static assets and load via `<link>` with no bundler.
  - **`@baggiponte/slides` (Slidev)**: consumes `tokens.css`, `fonts.css`, and `tokens.json` (`setup/shiki.ts`) with projector-scaled typography, layouts (`cover`, `default`, `code`, `quote`, `section`), tables, and token-driven SVG charts. It currently stays `"private": true` in this monorepo (`"@baggiponte/design": "workspace:*"`) for internal decks (`just talk <slug>`); external repos can reuse it today via packed tarballs (`pnpm --filter @baggiponte/design pack` + `pnpm --filter @baggiponte/slides pack`, with `@slidev/cli` and the two Fontsource packages from npm/cache) or a local path, and publishing it later only requires publishing the matching `@baggiponte/design` version first and removing `"private": true` while keeping `"files"` scoped to the theme surface. See `packages/slides/README.md`.

See `packages/design/README.md` for copy-paste adoption snippets and versioning/release details (`publish-design.yaml` publishes via npm OIDC when a version bump in `packages/design/package.json` merges to `main`).

## Token Architecture

Edit `packages/design/tokens.json`, run `node packages/design/src/build.ts`, and commit both files. `packages/design/src/css.test.ts` fails if `tokens.css` drifts from `tokens.json` or if dark mode omits any light token.

- **Palette (`color.light` / `color.dark`)**: `--paper`, `--ink`, `--muted`, `--line` (hairlines), `--rule` (interactive borders and section rules), `--accent`, `--mark`, `--code-bg`, `--code-line`, `--code-muted`, plus semantic tokens `--on-accent`, `--ok`, `--danger`, `--backdrop`, and elevation shadows `--shadow-sm`, `--shadow-md`, `--shadow-lg`.
- **Typography (`font`)**: `--sans` (Instrument Sans Variable), `--display` (Bricolage Grotesque Variable), `--mono` (system monospace stack).
- **Spacing (`space`)**: 4px rhythm (`--space-1` 4px through `--space-24` 96px).
- **Layout (`layout`)**: `--container-max` (1100px), `--container-reading` (`clamp(560px, 60vw, 760px)`), `--gutter-desktop` (32px), `--gutter-mobile` (16px).
- **Borders & Radii (`border`, `radius`)**: `--border-width` (1px), `--border-width-strong` (2px); `--radius-sm` (6px), `--radius-md` (10px), `--radius-lg` (16px), `--radius-pill` (999px).
- **Focus & Targets (`focus`, `target`)**: `--focus-width` (2px), `--focus-offset` (2px), `--target-min` (44px), `--target-compact` (36px).
- **Layering & Motion (`z`, `motion`)**: `--z-base` (1), `--z-sticky` (10), `--z-dropdown` (20), `--z-skip` (30), `--z-modal` (50), `--z-toast` (60); `--ease-out`, `--duration-fast` (140ms), `--duration-base` (220ms).

## Interaction Principles

- **Visible focus**: `:focus-visible` draws a 2px `--accent` outline on every interactive element, explicitly declared after `all: unset` controls. Selected states (such as active Preferiresti swatches) use `box-shadow` so they never suppress `:focus-visible`.
- **Signifiers & feedback**: Interactive borders use `--rule` (with `--ink` hover guarded by `@media (hover: hover)`); decorative hairlines use `--line`. Buttons share subtle `:active` press feedback and consistent `opacity: 0.48` disabled styling.
- **Touch targets**: Header controls never shrink below `--target-compact` (`36×36px`) via `flex-shrink: 0`. Compact map pins and timeline dots keep their compact visual geometry in `::before` while exposing `>= 28×28px` button hit boxes.
- **Keyboard & error semantics**: Modals trap `Tab` and restore focus to their opener on `Escape`. Menus support arrow-key navigation and return focus on `Escape`. Decorative arrows carry `aria-hidden="true"` and decorative CSS `::before` markers specify `/ ""`. Validation errors use `--danger` and `aria-invalid="true"` rather than overloading brand `--accent`.

## Intentional Domain Exceptions

A small, explicit allowlist in `scripts/design-tokens.test.ts` preserves authentic domain visuals outside the warm-paper palette:

- **LinkedIn preview** (`src/plugins/tools/formatter/style.css`, `.li-*`): fixed white feed chrome and system UI font so the preview matches LinkedIn.
- **Preferiresti story canvas** (`src/plugins/tools/preferiresti/style.css`): `Barlow Condensed` (`Story`) `@font-face` and 9:16 PNG gradient presets.
- **Media cards** (`src/plugins/card/card.css`): dusk SVG cover fallback, vinyl groove shading, and YouTube/Spotify brand marks.
- **Organiser logo tiles** (`src/styles/talks.css`, `img.logo`): white `#fff` tile so dark conference marks stay readable in dark mode.
- **Historical Slidev decks** (`decks/`) and Shiki syntax themes (`vitesse-light` / `vitesse-dark`): untouched as imported.

## Guardrails & Verification

- `scripts/design-tokens.test.ts` fails if any `src/**/*.css` introduces hardcoded colour literals or raw `font-family` declarations outside the allowlist above.
- `scripts/design-package.test.ts` packs `@baggiponte/design`, validates exact exports, dynamic manifest version, MIT license, and unpacked size (`< 15 KB`, zero font binaries), installs the `.tgz` offline into an isolated `os.tmpdir()` consumer to verify bare-specifier `exports` resolution, ESM JSON import, unexported-path rejection, and a real Vite CSS bundle, and verifies single-source-of-truth token propagation across `blog` and `@baggiponte/slides`.
- `packages/design/src/css.test.ts` checks `tokens.json` ↔ `tokens.css` sync, light/dark parity, `base.css`/`fonts.css` invariants, and WCAG 2.1 contrast ratios.
- Playwright specs (`tests/blog.spec.ts`, `tests/talks.spec.ts`, `tests/tools.spec.ts`, `tests/workout.spec.ts`) verify focus rings, modal focus restoration, mobile header target sizes, formatter copy toast, keyboard talk highlighting, workout `aria-invalid`, and dark-mode `#copySpecBtn` contrast.
- Run `pnpm lint`, `pnpm typecheck`, `pnpm test:unit`, `pnpm build`, `pnpm build:slides-theme`, and `pnpm test` before merging.
