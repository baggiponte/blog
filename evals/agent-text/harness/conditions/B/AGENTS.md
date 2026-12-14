# Judgment calls

The mechanical rules (lowercase titles, one paragraph per line, notebook bundles, design tokens, `.ts` imports, the talks data) are checks: `pnpm lint`, `pnpm typecheck` and `pnpm test:unit` run before every push, and CI builds the site and runs `pnpm test`. What follows is what they can't catch.

- Put each feature the blog adds on top of Astro in its own `src/plugins/<name>/` folder, with its tests and styles.
- Keep logic in `.ts` modules and `.astro` frontmatter to wiring: `tsc` doesn't check `.astro` files.
- Test behaviour, not the renderer restating itself: a test must be able to fail when the code is wrong.
- Fix lint errors rather than silencing them.
- Keep the Slidev decks in `decks/` as imported, apart from build fixes; start new ones with `just talk <slug>`.
- Create notebook posts with `just notebook` and add their dependencies from marimo; never write the PEP 723 header by hand.
- Bump `packages/design`'s version only when the editor or brag should get a token change: merging the bump publishes it to npm.
- Commit atomically: one logical change per commit.
