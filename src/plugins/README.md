# plugins

Everything the blog adds on top of Astro that can be switched on or off. Each folder is one feature with its code, tests and styles. Astro's own pieces (pages, content collections, the Markdown pipeline, images, sitemap, RSS) stay where Astro expects them.

| plugin       | what it does                                                                                                                                     | where it runs               | switch                                                                            |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------- | --------------------------------------------------------------------------------- |
| `decks/`     | builds every Slidev deck in `decks/` into `/talks/<slug>/` and writes its rewrites to `_redirects`                                               | build                       | `decks()` in `astro.config.ts`                                                    |
| `redirects/` | a permanent `/x → /x/` redirect for every page, instead of Cloudflare's temporary ones                                                           | build                       | `permanentRedirects()` in `astro.config.ts`, after `decks()`                      |
| `fonts/`     | an Astro font provider that serves the installed Fontsource packages, so Astro preloads the latin files                                          | build                       | `fonts` in `astro.config.ts`                                                      |
| `preview/`   | the link preview (Open Graph and X card) of every post: its title and an accent dot, drawn at `/blog/<slug>.png` in the site's fonts and colours | build                       | `src/pages/blog/[slug].png.ts`, and the `image` prop of `src/layouts/Base.astro`  |
| `card/`      | a ` ```card ` block becomes a link, song, podcast or video card                                                                                  | build (HTML), browser (CSS) | `remarkCard` in `src/lib/markdown.ts`, and `card.css` in `src/layouts/Base.astro` |

Astro 7 takes remark plugins from the Markdown processor in `src/lib/markdown.ts`, not from integrations, so a Markdown feature's switch is its line in that list. Switching the card off leaves a ` ```card ` block as a YAML code block.
