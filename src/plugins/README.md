# plugins

Everything the blog adds on top of Astro that can be switched on or off. Each folder is one feature with its code, tests and styles. Astro's own pieces (pages, content collections, the Markdown pipeline, images, sitemap, RSS) stay where Astro expects them.

Astro 7 takes remark plugins from the Markdown processor in `src/lib/markdown.ts`, not from integrations, so a Markdown feature's switch is its line in that list.

- `redirects/`: writes permanent `/x → /x/` redirects instead of Cloudflare's temporary ones.
- `fonts/`: serves the installed Fontsource packages through an Astro font provider so Astro preloads the latin files.
- `card/`: switching it off leaves a ` ```card ` block as a YAML code block.
- `tools/`: the browser tools at `/tools/` (formatter, preferiresti, workout), each a page in `src/pages/tools/` with its script and styles here; `catalog.ts` lists them for the index and the tests.
