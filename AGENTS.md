# General directives

- Titles, both for the blog and the articles, should be lowercase.
- In posts every line of text is its own paragraph: write one paragraph per line and never hard-wrap prose.
- Work on feature branches, never directly on `main`
- Delete branches after merging
- Commit frequently and atomically - Each commit should represent one logical change

# Plugins

- Put each feature the blog adds on top of Astro in its own `src/plugins/<name>/` folder, with its tests and styles.

# Design

- Colours, fonts and code themes live in `packages/design/tokens.json`, published as `@baggiponte/design` for the editor and brag. After editing it, run `node packages/design/src/build.ts` and commit the regenerated `tokens.css`; bump the package version when other repos should get the change: merging the bump to main publishes it to npm.
- Never hard-code a palette colour or font outside `packages/design/`.

# Drafting editor

- The drafting and proofreading UI lives in the standalone `baggiponte/moka` repository, not in this repo. It edits hand-written bundles only and guards marimo notebook posts.

# Marimo notebook posts

- Edit post metadata in the bundle's `index.md`, and notebook content in its `.py`.
- Never hand-edit a notebook's generated `.md`; regenerate it with `just marimo-export`.
- Keep exactly one notebook `.py` per bundle directory.
- Create notebook posts with `just notebook` and add dependencies from marimo's package manager; never write or edit a notebook's PEP 723 header by hand.

# Talks

- Add talks and editions in `content/talks/talks.json`; deck links are `/talks/<slug>/`.
- Keep Slidev decks in `decks/` as imported, apart from build fixes; don't move old decks onto the slides theme unless asked.
- Start new decks with `just talk <slug>` so they use `packages/slides/`; put shared colours and fonts in `packages/design/tokens.json`, not in the theme.

# Code

- Run `pnpm lint`, `pnpm typecheck`, `pnpm test:unit` and `pnpm test` (after `pnpm build`) before finishing; while iterating on `.ts`-only edits, skip redundant `astro sync` and narrow checks with `TSRS_LINT_RUN_EXTERNAL_CODE=1 pnpm exec oxlint --type-aware --format agent <paths>`, `pnpm exec tsrs --runExternalCode --noEmit`, `node --test <file>`, and `pnpm test <spec>`.
- Keep logic in `.ts` modules and `.astro` frontmatter to wiring, so it can be unit tested. `tsrs` checks `.astro` files only with `--runExternalCode` (the Astro content mapper in `tsconfig.json`): `pnpm typecheck` passes it.
- Deck builds are cached by content hash in `node_modules/.cache/decks/`; set `NO_DECK_CACHE=1` to force a cold Slidev rebuild.
- Write relative imports with their `.ts` extension; Node runs the build script and the unit tests without a bundler.
- Fix lint errors rather than silencing them; an `oxlint-disable` needs an inline `-- <reason>` explaining why the rule doesn't apply.
- Test behaviour, not the renderer restating itself: a test must be able to fail when the code is wrong.
