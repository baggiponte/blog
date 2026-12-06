# Blog

## Deploy

Production is the Cloudflare Worker `blog` on `baggiponte.com` and `www.baggiponte.com`, deployed by Workers Builds on every push to `main`. Its build settings live in the Cloudflare dashboard:

| setting                      | value                                       |
| ---------------------------- | ------------------------------------------- |
| Git repository               | `baggiponte/blog`, production branch `main` |
| Build command                | `pnpm build`                                |
| Deploy command               | `pnpm run deploy`                           |
| Non-production branch builds | off (GitHub CI checks PRs)                  |

`cf build` is not used directly because it detects Astro and expects the Cloudflare adapter, which a fully static site does not need. Roll back by restoring a previous Worker version in Cloudflare.

On GitHub, secret scanning with push protection is enabled, a ruleset protects `main` from deletion and force pushes, and `main` is checked by Workers Builds itself.

## Writing

Each line of text in a post is its own paragraph: write one paragraph per line and never hard-wrap prose. Wrap text in `==double equals==` to highlight it.

A ` ```card ` block becomes a link, song, podcast or video card: only `url` is required (the link determines the type and fallback metadata), and the build never fetches anything.

Drafting and proofreading run in the standalone `baggiponte/editor` app. Ask Claude to proofread a post and it writes gitignored `suggestions.json` next to `index.md` instead of editing the post, for inline review in `baggiponte/editor`; `scripts/check-suggestions.ts` checks the file.

## Marimo Notebook Posts

When `index.md` sets `notebook:`, it has no body of its own and renders the generated Markdown instead. Keep one `.py` notebook per bundle directory and never hand-edit generated `*.md` files.

## Talks

Existing Slidev decks in `decks/` are kept as imported apart from build fixes. The logos in `public/talks/logos/` are the organisers' own marks, shown only to name the venue.

The talks used to live in `baggiponte/talks` at `talks.baggiponte.com`; their history is in this repo's log under `talks/`, before the move into this layout.

## Docs

`docs/frontend-glossary.html` is a standalone reference page (not part of the built site); open it straight from disk in a browser.
