import { parseArgs } from "node:util";

import { checkDraft, createDraftBundle, dirForTitle, newPostMarkdown } from "../src/lib/draft.ts";
import { formatSchema } from "../src/lib/post-schema.ts";

// Writes a draft bundle so `just new`, `just tidbit` and `just notebook` name folders and fill in frontmatter alike.
// Prints the folder name for the justfile.
//   node scripts/new-post.ts [--notebook <name>.md] <post|tidbits> <title words…>

const usage = "usage: node scripts/new-post.ts [--notebook <name>.md] <post|tidbits> <title…>";

try {
  const { values, positionals } = parseArgs({ options: { notebook: { type: "string" } }, allowPositionals: true });
  const [format, ...words] = positionals;
  const title = words.join(" ");
  const parsed = formatSchema.safeParse(format);
  if (!parsed.success || title === "") {
    console.error(usage);
    process.exit(2);
  }

  const dir = dirForTitle(title);
  const markdown = newPostMarkdown(
    { title, description: "", format: parsed.data, notebook: values.notebook },
    new Date(),
  );
  // Catches a notebook name the content collection would refuse before any folder is made.
  checkDraft(markdown);
  await createDraftBundle("content/blog", dir, markdown);
  console.log(dir);
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exit(1);
}
