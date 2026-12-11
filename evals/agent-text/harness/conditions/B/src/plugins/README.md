# plugins

Everything the blog adds on top of Astro that can be switched on or off. Each folder is one feature with its code, tests and styles. Astro's own pieces (pages, content collections, the Markdown pipeline, images, sitemap, RSS) stay where Astro expects them.

Astro 7 takes remark plugins from the Markdown processor in `src/lib/markdown.ts`, not from integrations, so a Markdown feature's switch is its line in that list.
