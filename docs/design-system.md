# design system

The visual language of `baggianate.com` lives in `packages/design/tokens.json` (`@baggiponte/design`), which generates `packages/design/tokens.css` via `node packages/design/src/build.ts`. All site stylesheets (`src/styles/`, `src/plugins/`) consume those custom properties rather than hard-coding colours or font stacks.

## Token Architecture

Edit `packages/design/tokens.json`, run `node packages/design/src/build.ts`, and commit both files. `packages/design/src/css.test.ts` fails if `tokens.css` drifts from `tokens.json` or if dark mode omits any light token.

- **Palette (`color.light` / `color.dark`)**: `--paper`, `--ink`, `--muted`, `--line` (hairlines), `--rule` (interactive borders and section rules), `--accent`, `--mark`, `--code-bg`, `--code-line`, `--code-muted`, plus semantic tokens `--on-accent`, `--ok`, `--danger`, `--backdrop`, and elevation shadows `--shadow-sm`, `--shadow-md`, `--shadow-lg`.
- **Typography (`font`)**: `--sans` (Instrument Sans Variable), `--display` (Bricolage Grotesque Variable), `--mono` (system monospace stack). Astro's font config (`astro.config.ts`) maps `--sans` and `--display` to metric-matched preloaded webfont variables while keeping `--mono` intact.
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
- `packages/design/src/css.test.ts` checks `tokens.json` ↔ `tokens.css` sync and light/dark parity.
- Playwright specs (`tests/blog.spec.ts`, `tests/talks.spec.ts`, `tests/tools.spec.ts`, `tests/workout.spec.ts`) verify focus rings, modal focus restoration, mobile header target sizes, formatter copy toast, keyboard talk highlighting, and workout `aria-invalid` behaviour.
- Run `pnpm lint`, `pnpm typecheck`, `pnpm test:unit`, `pnpm build`, and `pnpm test` before merging.
